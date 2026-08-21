import numpy as np
import torch

from moge.utils import multiview


def test_focal_from_intrinsics_inverts_v3_formula():
    aspect_ratio = 4 / 3
    focal = torch.tensor(0.9)
    fx = focal / 2 * (1 + aspect_ratio**2) ** 0.5 / aspect_ratio
    k_norm = torch.tensor(
        [[fx, 0.0, 0.5], [0.0, fx * aspect_ratio, 0.5], [0.0, 0.0, 1.0]])
    out = multiview.focal_from_intrinsics(k_norm, aspect_ratio)
    torch.testing.assert_close(out, focal, rtol=1e-6, atol=0)


def test_metric_depth_mapping_roundtrip():
    raw_logz = torch.randn(8, 8) * 0.3
    log_scale, shift = torch.tensor(0.4), torch.tensor(0.2)
    d = multiview.metric_depth(raw_logz, log_scale, shift)
    torch.testing.assert_close(
        d, torch.exp(log_scale) * (torch.exp(raw_logz) + shift))
    # Invertible back to raw logz.
    back = torch.log(d / torch.exp(log_scale) - shift)
    torch.testing.assert_close(back, raw_logz, rtol=1e-5, atol=1e-6)


def test_init_gauges_recovers_known_shift():
    # Build affine points = GT camera points with z shifted by -t_true;
    # init_gauges must recover shift ≈ t_true given the true focal.
    torch.manual_seed(0)
    h, w = 32, 32
    aspect_ratio = 1.0
    focal_true = torch.tensor(1.0)
    fx = focal_true / 2 * (1 + aspect_ratio**2) ** 0.5 / aspect_ratio
    k_norm = torch.tensor(
        [[fx, 0.0, 0.5], [0.0, fx, 0.5], [0.0, 0.0, 1.0]])
    depth_true = 2.0 + torch.rand(h, w)
    pts = multiview.unproject_depth(depth_true, k_norm)
    t_true = 0.7
    affine = pts.clone()
    affine[..., 2] -= t_true
    raw_coord = torch.stack(
        [affine[..., 0] / affine[..., 2],
         affine[..., 1] / affine[..., 2],
         torch.log(affine[..., 2])], dim=-1)[None]

    class _FakeModel:
        def _remap_points(self, coords):
            z = coords[..., 2].exp()
            return torch.stack(
                [coords[..., 0] * z, coords[..., 1] * z, z], dim=-1)

    log_scales, shifts = multiview.init_gauges(
        _FakeModel(), [raw_coord], [torch.ones(1, h, w, dtype=bool)],
        [k_norm], [aspect_ratio])
    assert abs(shifts[0].item() - t_true) < 0.05
    assert abs(log_scales[0].item()) < 1e-6  # no scale head -> 0
