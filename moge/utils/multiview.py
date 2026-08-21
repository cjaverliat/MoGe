"""Training-free multiview refinement utilities for MoGe-3.

Camera convention: OpenCV (x right, y down, z forward); ``c2w`` maps
camera coordinates to world coordinates. Intrinsics are pixel-unit 3x3
matrices at I/O boundaries and normalized (divided by image size)
internally.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclasses.dataclass
class Frame:
    """One calibrated view: image file, pixel intrinsics, OpenCV c2w."""
    file: str
    intrinsics: np.ndarray  # (3, 3), pixel units
    c2w: np.ndarray  # (4, 4)


def opengl_to_opencv_c2w(c2w: np.ndarray) -> np.ndarray:
    """Converts an OpenGL camera-to-world pose to OpenCV convention."""
    return c2w @ np.diag([1.0, -1.0, -1.0, 1.0])


def normalize_intrinsics(
    intrinsics: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Normalizes pixel-unit intrinsics by image size (uv in [0, 1])."""
    scale = np.diag([1.0 / width, 1.0 / height, 1.0])
    return scale @ intrinsics


def _load_simple(data: dict) -> list[Frame]:
    frames = []
    for entry in data["frames"]:
        name = entry.get("file", "<missing file key>")
        intrinsics = np.asarray(entry.get("K"), dtype=np.float64)
        c2w = np.asarray(entry.get("c2w"), dtype=np.float64)
        if intrinsics.shape != (3, 3):
            raise ValueError(
                f"Frame {name}: K must be 3x3, got {intrinsics.shape}")
        if c2w.shape != (4, 4):
            raise ValueError(
                f"Frame {name}: c2w must be 4x4, got {c2w.shape}")
        frames.append(Frame(file=name, intrinsics=intrinsics, c2w=c2w))
    return frames


def _load_transforms(data: dict) -> list[Frame]:
    frames = []
    for entry in data["frames"]:
        name = entry.get("file_path", "<missing file_path>")
        c2w_gl = np.asarray(entry["transform_matrix"], dtype=np.float64)
        if c2w_gl.shape != (4, 4):
            raise ValueError(
                f"Frame {name}: transform_matrix must be 4x4, "
                f"got {c2w_gl.shape}")
        width = entry.get("w", data.get("w"))
        height = entry.get("h", data.get("h"))
        fl_x = entry.get("fl_x", data.get("fl_x"))
        if fl_x is None:
            angle_x = entry.get("camera_angle_x", data.get("camera_angle_x"))
            if angle_x is None or width is None:
                raise ValueError(
                    f"Frame {name}: need fl_x or (camera_angle_x and w)")
            fl_x = 0.5 * width / np.tan(0.5 * angle_x)
        fl_y = entry.get("fl_y", data.get("fl_y", fl_x))
        cx = entry.get("cx", data.get("cx", width / 2 if width else None))
        cy = entry.get("cy", data.get("cy", height / 2 if height else None))
        if cx is None or cy is None:
            raise ValueError(f"Frame {name}: need cx/cy or w/h")
        intrinsics = np.array(
            [[fl_x, 0.0, cx], [0.0, fl_y, cy], [0.0, 0.0, 1.0]])
        frames.append(Frame(
            file=name, intrinsics=intrinsics,
            c2w=opengl_to_opencv_c2w(c2w_gl)))
    return frames


def load_camera_file(path: str | Path) -> list[Frame]:
    """Loads calibrated frames from a camera JSON file.

    Supports the simple OpenCV format ``{"frames": [{"file", "K",
    "c2w"}]}`` and NeRF-style ``transforms.json`` (OpenGL poses,
    converted to OpenCV).

    Raises:
        ValueError: If a frame has malformed camera data.
    """
    data = json.loads(Path(path).read_text())
    if "frames" not in data:
        raise ValueError(f"{path}: no 'frames' key")
    first = data["frames"][0] if data["frames"] else {}
    if "transform_matrix" in first:
        return _load_transforms(data)
    return _load_simple(data)


def uv_grid(height: int, width: int, device, dtype) -> torch.Tensor:
    """Pixel-center uv coordinates in [0, 1], shape (H, W, 2)."""
    u = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    v = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1)


def unproject_depth(
    depth: torch.Tensor, intrinsics: torch.Tensor
) -> torch.Tensor:
    """Unprojects a z-depth map to camera-space points.

    Args:
        depth: (H, W) z-depth.
        intrinsics: (3, 3) normalized intrinsics.

    Returns:
        (H, W, 3) camera-space points.
    """
    height, width = depth.shape
    uv = uv_grid(height, width, depth.device, depth.dtype)
    ones = torch.ones_like(uv[..., :1])
    rays = torch.cat([uv, ones], dim=-1) @ torch.linalg.inv(intrinsics).T
    return rays * depth[..., None]


def transform_points(
    points: torch.Tensor, matrix: torch.Tensor
) -> torch.Tensor:
    """Applies a (4, 4) homogeneous transform to (..., 3) points."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def project_points(
    points: torch.Tensor, intrinsics: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projects camera-space points to normalized uv and z-depth.

    Returns:
        uv: (..., 2) in [0, 1] (unbounded outside the frustum).
        depth: (...,) z-depth (may be <= 0 behind the camera).
    """
    depth = points[..., 2]
    projected = points @ intrinsics.T
    uv = projected[..., :2] / depth[..., None].clamp_min(1e-9)
    return uv, depth


def sample_map(map_: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinearly samples an (H, W) or (H, W, C) map at uv in [0, 1]."""
    squeeze = map_.ndim == 2
    if squeeze:
        map_ = map_[..., None]
    grid = (uv * 2.0 - 1.0).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(
        map_.permute(2, 0, 1)[None],
        grid, mode="bilinear", align_corners=False,
        padding_mode="border")
    sampled = sampled[0, :, 0, :].T.reshape(*uv.shape[:-1], map_.shape[-1])
    return sampled[..., 0] if squeeze else sampled
