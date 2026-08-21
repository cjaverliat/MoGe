import numpy as np
import torch

from moge.utils import multiview
from tests import helpers


K_NORM = np.array([[1.2, 0.0, 0.5], [0.0, 1.6, 0.5], [0.0, 0.0, 1.0]])
H, W = 48, 64


def _two_view_plane():
    plane_n, plane_d = np.array([0.0, 0.0, 1.0]), 3.0
    c2w_a = helpers.look_at_c2w([0.0, 0.0, 0.0], [0.0, 0.0, 3.0])
    c2w_b = helpers.look_at_c2w([0.8, 0.0, 0.2], [0.0, 0.0, 3.0])
    d_a = helpers.plane_depth(K_NORM, c2w_a, H, W, plane_n, plane_d)
    d_b = helpers.plane_depth(K_NORM, c2w_b, H, W, plane_n, plane_d)
    k = torch.as_tensor(K_NORM, dtype=torch.float32)
    c2ws = [torch.as_tensor(c, dtype=torch.float32) for c in (c2w_a, c2w_b)]
    masks = [torch.isfinite(d) for d in (d_a, d_b)]
    return [d_a, d_b], masks, [k, k], c2ws


def test_energy_near_zero_at_ground_truth():
    depths, masks, ks, c2ws = _two_view_plane()
    e = multiview.consistency_energy(depths, masks, ks, c2ws)
    assert e.item() < 1e-4


def test_energy_positive_under_perturbation():
    depths, masks, ks, c2ws = _two_view_plane()
    depths[0] = depths[0] * 1.10  # 10% depth error on view a
    e = multiview.consistency_energy(depths, masks, ks, c2ws)
    assert e.item() > 1e-3


def test_energy_gradient_descends():
    depths, masks, ks, c2ws = _two_view_plane()
    scale = torch.tensor(1.10, requires_grad=True)
    e = multiview.consistency_energy(
        [depths[0] * scale, depths[1]], masks, ks, c2ws)
    e.backward()
    # Increasing the erroneous scale must increase the energy.
    assert scale.grad.item() > 0


def test_occlusion_dropped():
    # View a's right half is pushed behind the z=3 surface that b sees
    # there: b cannot observe those points, so their residuals are
    # occlusion artifacts and must be dropped, not penalized.
    depths, masks, ks, c2ws = _two_view_plane()
    occluded = depths[0].clone()
    occluded[:, W // 2:] *= 1.5  # push right half to z~4.5, behind b
    _, weight = multiview.cross_view_residual(
        occluded, masks[0], depths[1], masks[1], ks[0], ks[1],
        torch.linalg.inv(c2ws[1]) @ c2ws[0])
    assert weight[:, W - 8:].float().mean().item() < 0.5
    assert weight[:, :8].float().mean().item() > 0.9  # untouched half kept


def test_in_front_disagreement_kept():
    # The mirror case: a's right half in *front* of b's surface is a
    # genuine cross-view disagreement, so it keeps full weight.
    depths, masks, ks, c2ws = _two_view_plane()
    closer = depths[0].clone()
    closer[:, W // 2:] *= 2.0 / 3.0  # bring right half to z~2
    residual, weight = multiview.cross_view_residual(
        closer, masks[0], depths[1], masks[1], ks[0], ks[1],
        torch.linalg.inv(c2ws[1]) @ c2ws[0])
    assert weight[:, W - 8:].float().mean().item() > 0.5
    assert residual[:, W - 8:].mean().item() > 0.1


def test_no_overlap_returns_zero():
    depths, masks, ks, _ = _two_view_plane()
    # Two cameras facing opposite directions: no overlap.
    c2w_a = torch.as_tensor(
        helpers.look_at_c2w([0.0, 0.0, 0.0], [0.0, 0.0, 3.0]),
        dtype=torch.float32)
    c2w_b = torch.as_tensor(
        helpers.look_at_c2w([0.0, 0.0, 0.0], [0.0, 0.0, -3.0]),
        dtype=torch.float32)
    e = multiview.consistency_energy(depths, masks, ks, [c2w_a, c2w_b])
    assert e.item() == 0.0
