import numpy as np
import torch

from moge.utils import multiview
from tests import helpers


K_NORM = np.array([[1.2, 0.0, 0.5], [0.0, 1.6, 0.5], [0.0, 0.0, 1.0]])


def test_unproject_project_roundtrip():
    k = torch.as_tensor(K_NORM, dtype=torch.float32)
    depth = torch.rand(24, 32) + 0.5
    pts = multiview.unproject_depth(depth, k)
    uv, d = multiview.project_points(pts, k)
    torch.testing.assert_close(d, depth, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        uv, multiview.uv_grid(24, 32, "cpu", torch.float32),
        rtol=1e-5, atol=1e-5)


def test_transform_points_roundtrip():
    c2w = torch.as_tensor(
        helpers.look_at_c2w([1.0, -2.0, 0.5], [0.0, 0.0, 3.0]),
        dtype=torch.float32)
    pts = torch.rand(10, 3)
    world = multiview.transform_points(pts, c2w)
    back = multiview.transform_points(world, torch.linalg.inv(c2w))
    torch.testing.assert_close(back, pts, rtol=1e-4, atol=1e-5)


def test_cross_view_plane_depth_agrees():
    # GT plane depths from two views must reproject onto each other.
    h, w = 48, 64
    plane_n, plane_d = np.array([0.0, 0.0, 1.0]), 3.0  # plane z=3 in world
    c2w_a = helpers.look_at_c2w([0.0, 0.0, 0.0], [0.0, 0.0, 3.0])
    c2w_b = helpers.look_at_c2w([0.8, 0.0, 0.2], [0.0, 0.0, 3.0])
    d_a = helpers.plane_depth(K_NORM, c2w_a, h, w, plane_n, plane_d)
    d_b = helpers.plane_depth(K_NORM, c2w_b, h, w, plane_n, plane_d)
    k = torch.as_tensor(K_NORM, dtype=torch.float32)
    pts_a = multiview.unproject_depth(d_a, k)
    world = multiview.transform_points(
        pts_a, torch.as_tensor(c2w_a, dtype=torch.float32))
    pts_in_b = multiview.transform_points(
        world, torch.linalg.inv(torch.as_tensor(c2w_b, dtype=torch.float32)))
    uv_b, d_ab = multiview.project_points(pts_in_b, k)
    sampled = multiview.sample_map(d_b, uv_b)
    valid = ((uv_b > 0.02) & (uv_b < 0.98)).all(-1)
    torch.testing.assert_close(
        sampled[valid], d_ab[valid], rtol=1e-2, atol=1e-3)


def test_sample_map_matches_direct_indexing():
    m = torch.arange(12.0).reshape(3, 4)
    # uv at the exact center of pixel (row=1, col=2).
    uv = torch.tensor([[(2 + 0.5) / 4, (1 + 0.5) / 3]])
    out = multiview.sample_map(m, uv)
    torch.testing.assert_close(out[0], torch.tensor(6.0))
