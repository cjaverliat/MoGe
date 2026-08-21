"""Analytic multiview test fixtures: exact GT depth, exact cameras."""
import numpy as np
import torch


def look_at_c2w(eye, target, up=(0.0, -1.0, 0.0)):
    """OpenCV c2w: z forward toward target, y down-ish."""
    eye, target, up = (np.asarray(v, dtype=np.float64)
                       for v in (eye, target, up))
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(up, z) * -1.0  # keep right-handed with y-down up vector
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


def plane_depth(k_norm, c2w, height, width, plane_normal, plane_d):
    """GT z-depth of plane {n·X = d} seen from a pinhole camera.

    Returns (H, W) torch fp32 depth; inf where the ray misses the plane.
    """
    from moge.utils import multiview
    uv = multiview.uv_grid(height, width, "cpu", torch.float32)
    ones = torch.ones_like(uv[..., :1])
    k_inv = torch.linalg.inv(torch.as_tensor(k_norm, dtype=torch.float32))
    rays_cam = torch.cat([uv, ones], -1) @ k_inv.T  # z-component == 1
    rot = torch.as_tensor(c2w[:3, :3], dtype=torch.float32)
    origin = torch.as_tensor(c2w[:3, 3], dtype=torch.float32)
    rays_world = rays_cam @ rot.T
    n = torch.as_tensor(plane_normal, dtype=torch.float32)
    denom = rays_world @ n
    depth = (plane_d - origin @ n) / denom
    depth = torch.where(depth > 0, depth, torch.inf)
    return depth
