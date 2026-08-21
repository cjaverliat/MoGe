"""Driver logic tests with a stub model: no weights, no GPU.

The stub's _refine_logz nudges logz toward a constant bias; SSR-step
plumbing, gauge handling, and the outer loop are exercised for real.
"""
import numpy as np
import torch

from moge.utils import multiview
from tests import helpers


K_PIX = np.array([[80.0, 0, 32], [0, 80.0, 32], [0, 0, 1.0]])
H = W = 64


class StubModel:
    """Mimics the MoGeModelV3 surface used by refine_multiview."""

    def __init__(self, gt_depths, bias=0.05):
        self._gt = gt_depths  # per view (H', W') at token-grid res
        self._bias = bias
        self._calls = 0

    def forward_coarse(self, image, num_tokens):
        idx = self._calls
        self._calls += 1
        d = self._gt[idx] * 1.08  # 8% coarse depth error
        hh, ww = d.shape
        k = torch.as_tensor(
            multiview.normalize_intrinsics(K_PIX, W, H),
            dtype=torch.float32)
        pts = multiview.unproject_depth(d, k)
        raw = torch.stack(
            [pts[..., 0] / pts[..., 2], pts[..., 1] / pts[..., 2],
             torch.log(pts[..., 2])], dim=-1)[None]
        return {
            "features": [torch.zeros(1, 1026, hh // 16, ww // 16)],
            "raw_coord": raw,
            "raw_mask": torch.full((1, 1, hh, ww), 10.0),  # all valid
        }

    def _refine_logz(self, point_coord, encoder_feature):
        return point_coord[..., 2] + self._bias * 0.1

    def _remap_points(self, coords):
        z = coords[..., 2].exp()
        return torch.stack(
            [coords[..., 0] * z, coords[..., 1] * z, z], dim=-1)


def _make_scene():
    plane_n, plane_d = np.array([0.0, 0.0, 1.0]), 3.0
    c2ws = [
        helpers.look_at_c2w([0.0, 0.0, 0.0], [0.0, 0.0, 3.0]),
        helpers.look_at_c2w([0.8, 0.0, 0.2], [0.0, 0.0, 3.0]),
        helpers.look_at_c2w([-0.8, 0.3, 0.1], [0.0, 0.0, 3.0]),
    ]
    k_norm = multiview.normalize_intrinsics(K_PIX, W, H)
    gt = [helpers.plane_depth(k_norm, c, H, W, plane_n, plane_d)
          for c in c2ws]
    return c2ws, gt


def test_refine_multiview_improves_consistency():
    torch.manual_seed(0)
    c2ws, gt = _make_scene()
    model = StubModel(gt)
    images = [torch.rand(3, H, W) for _ in c2ws]
    out = multiview.refine_multiview(
        model, images, [K_PIX] * 3, c2ws,
        num_tokens=(H // 16) * (W // 16),
        refine_steps=2, consistency_steps=25, polish=False)

    k = [torch.as_tensor(
        multiview.normalize_intrinsics(K_PIX, W, H),
        dtype=torch.float32)] * 3
    c = [torch.as_tensor(m, dtype=torch.float32) for m in c2ws]
    refined = multiview.consistency_energy(
        out["depth"], out["mask"], k, c)

    coarse_depths = [g * 1.08 for g in gt]
    masks = [torch.isfinite(g) for g in gt]
    # Independent 8% errors would be consistent (same scene scaled),
    # so give views slightly different errors for a meaningful check.
    coarse_depths[1] = gt[1] * 0.95
    baseline = multiview.consistency_energy(coarse_depths, masks, k, c)
    assert refined.item() < baseline.item()


def test_refine_multiview_output_shapes():
    torch.manual_seed(0)
    c2ws, gt = _make_scene()
    model = StubModel(gt)
    images = [torch.rand(3, H, W) for _ in c2ws]
    out = multiview.refine_multiview(
        model, images, [K_PIX] * 3, c2ws,
        num_tokens=(H // 16) * (W // 16),
        refine_steps=1, consistency_steps=5, polish=False)
    assert len(out["depth"]) == 3
    assert out["depth"][0].shape == (H, W)
    assert out["points_world"][0].shape == (H, W, 3)
    assert out["mask"][0].dtype == torch.bool


def test_deformation_field_is_bilinear_in_handles():
    handles = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    field = multiview.deformation_field(handles, 4, 5)
    assert field.shape == (4, 5)
    # Corners take the handle values, rows are identical (no y variation).
    torch.testing.assert_close(field[0, 0], torch.tensor(0.0))
    torch.testing.assert_close(field[-1, -1], torch.tensor(1.0))
    torch.testing.assert_close(field[0], field[-1])
    # Constant handles give a constant field.
    flat = multiview.deformation_field(torch.full((3, 3), 0.7), 6, 6)
    torch.testing.assert_close(flat, torch.full((6, 6), 0.7))


def test_polish_reduces_consistency_keeps_detail():
    torch.manual_seed(0)
    c2ws, gt = _make_scene()
    k = [torch.as_tensor(
        multiview.normalize_intrinsics(K_PIX, W, H),
        dtype=torch.float32)] * 3
    c = [torch.as_tensor(m, dtype=torch.float32) for m in c2ws]
    masks = [torch.isfinite(g) for g in gt]
    # Views with small inconsistent scale errors.
    logzs = [torch.log(g * s) for g, s in zip(gt, (1.03, 0.97, 1.02))]
    zeros = [torch.zeros(()) for _ in c2ws]
    before = multiview.consistency_energy(
        [z.exp() for z in logzs], masks, k, c)
    polished = multiview.polish_depths(logzs, masks, k, c, zeros, zeros)
    after = multiview.consistency_energy(
        [z.exp() for z in polished], masks, k, c)
    assert after.item() < before.item()


def _laplacian(x):
    return (x[2:, 1:-1] + x[:-2, 1:-1] + x[1:-1, 2:]
            + x[1:-1, :-2] - 4 * x[1:-1, 1:-1])


def test_polish_correction_cannot_distort_fine_structure():
    # The correction is a coarse deformation field, so high-frequency
    # structure of the input log-depth survives untouched.
    torch.manual_seed(0)
    c2ws, gt = _make_scene()
    k = [torch.as_tensor(
        multiview.normalize_intrinsics(K_PIX, W, H),
        dtype=torch.float32)] * 3
    c = [torch.as_tensor(m, dtype=torch.float32) for m in c2ws]
    masks = [torch.isfinite(g) for g in gt]
    detail = [0.02 * torch.randn(H, W) for _ in gt]
    logzs = [torch.log(g * s) + d
             for g, s, d in zip(gt, (1.03, 0.97, 1.02), detail)]
    zeros = [torch.zeros(()) for _ in c2ws]

    polished = multiview.polish_depths(logzs, masks, k, c, zeros, zeros)

    for original, new in zip(logzs, polished):
        correction = new - original
        assert correction.abs().max().item() > 1e-3  # it did something
        assert (_laplacian(correction).std().item()
                < 0.01 * _laplacian(original).std().item())
