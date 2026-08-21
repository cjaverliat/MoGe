# Multiview SSR Refinement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Training-free multiview refinement for MoGe-3: N calibrated views jointly refined by interleaving native SSR steps with a differentiable cross-view consistency projection, plus a gradient-domain polish, producing N world-frame consistent depth maps and a fused point cloud.

**Architecture:** Per-view MoGe-3 coarse maps are gauge-aligned (known focal from K; per-view scale/shift solved) into a shared world frame. An outer loop alternates the pretrained `Sparse3DUNet` refiner step (`model._refine_logz`, weights untouched, one-voxel-per-pixel shell preserved) with a few Adam iterations minimizing a robust cross-view log-depth reprojection energy over per-pixel residuals and per-view gauges. A final polish re-optimizes with a gradient-preservation term instead of a value anchor.

**Tech Stack:** PyTorch (differentiable warping via `grid_sample`), click CLI, numpy, open3d (test rendering only), pytest.

**Spec:** `docs/superpowers/specs/2026-08-21-multiview-ssr-design.md`

**Deviations from spec (flagged for review):**
1. Gauge init reuses the existing `recover_focal_shift` (per-view, once, N is small) instead of a new batched torch solver; joint refinement of (s, t) then happens inside the Adam consistency problem. Same result, less new code.
2. The polish step is implemented as gradient-domain Adam optimization (same differentiable warping machinery, log-depth *gradient* matching replaces the value anchor) instead of a scipy `lsmr` sparse system. Same objective as the panorama solver in spirit, DRY with Tasks 2–3 code.

## Global Constraints

- Training-free: model weights are never modified; `Sparse3DUNet` is called only through `model._refine_logz`.
- Refiner and all consistency math run in fp32 (`v3.py:74-77`: fp16 collapses z-bins).
- Multiview geometry always uses the **calibrated** intrinsics/extrinsics, never network-recovered rays.
- All warping/optimization at each view's own token-grid resolution `(base_h*16, base_w*16)`; upsample to input resolution only at the end (mirrors `v3.py:181-192`).
- Camera convention: OpenCV (x right, y down, z forward), `c2w` maps camera to world. Normalized intrinsics internally: `K_norm = diag(1/W, 1/H, 1) @ K_pix` (matches repo's `utils3d` normalized-intrinsics convention with principal point ≈ 0.5).
- Code style: Google Python Style Guide, line length 80, pure functions in `moge/utils/multiview.py` except the driver.
- Python env: pixi. Run tests with `pixi run python -m pytest tests/ -v` (if pytest is missing: `pixi add pytest` first; if pixi tasks are not configured for this, fall back to the project venv's `python -m pytest`).
- Commits: Conventional Commits, subject-only, no AI attribution trailers.

## File Structure

- `moge/utils/multiview.py` — NEW. Camera I/O, projection/warp primitives, consistency energy, gauge init, driver `refine_multiview`, PLY export.
- `moge/model/v3.py` — MODIFY. Extract `forward_coarse` from `forward` (no behavior change).
- `moge/scripts/infer_multiview.py` — NEW. CLI.
- `moge/scripts/cli.py` — MODIFY. Register command.
- `tests/__init__.py`, `tests/helpers.py`, `tests/test_multiview_cameras.py`, `tests/test_multiview_warp.py`, `tests/test_multiview_energy.py`, `tests/test_multiview_gauge.py`, `tests/test_multiview_driver.py`, `tests/test_v3_forward_coarse.py` — NEW.
- `tests/render_testset.py`, `tests/test_e2e_multiview.py` — NEW (e2e, GPU + network download, marked `@pytest.mark.e2e`).

---

### Task 1: Camera I/O and conversions

**Files:**
- Create: `moge/utils/multiview.py`
- Create: `tests/__init__.py` (empty), `tests/test_multiview_cameras.py`

**Interfaces:**
- Produces:
  - `@dataclasses.dataclass Frame: file: str; intrinsics: np.ndarray  # (3,3) pixel units; c2w: np.ndarray  # (4,4) OpenCV cam-to-world`
  - `load_camera_file(path: str | Path) -> list[Frame]` — dispatches on content: NeRF `transforms.json` (has `"camera_angle_x"` or per-frame `"transform_matrix"`) vs simple format (`{"frames": [{"file", "K", "c2w"}]}`). Raises `ValueError` naming the offending frame on bad shapes.
  - `normalize_intrinsics(intrinsics: np.ndarray, width: int, height: int) -> np.ndarray`
  - `opengl_to_opencv_c2w(c2w: np.ndarray) -> np.ndarray` — flips Y and Z camera axes: `c2w @ diag(1, -1, -1, 1)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_multiview_cameras.py
import json
import numpy as np
import pytest

from moge.utils import multiview


def _write_simple(tmp_path, frames):
    p = tmp_path / "cameras.json"
    p.write_text(json.dumps({"frames": frames}))
    return p


def test_load_simple_format(tmp_path):
    k = [[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]
    c2w = np.eye(4).tolist()
    path = _write_simple(
        tmp_path, [{"file": "a.png", "K": k, "c2w": c2w}])
    frames = multiview.load_camera_file(path)
    assert len(frames) == 1
    assert frames[0].file == "a.png"
    np.testing.assert_allclose(frames[0].intrinsics, np.array(k))
    np.testing.assert_allclose(frames[0].c2w, np.eye(4))


def test_load_simple_bad_shape_names_frame(tmp_path):
    path = _write_simple(
        tmp_path, [{"file": "a.png", "K": [[1, 2], [3, 4]],
                    "c2w": np.eye(4).tolist()}])
    with pytest.raises(ValueError, match="a.png"):
        multiview.load_camera_file(path)


def test_load_transforms_json(tmp_path):
    # NeRF-style: OpenGL c2w, shared camera_angle_x.
    c2w_gl = np.eye(4)
    data = {
        "camera_angle_x": np.deg2rad(60.0),
        "w": 640, "h": 480,
        "frames": [{"file_path": "a.png",
                    "transform_matrix": c2w_gl.tolist()}],
    }
    p = tmp_path / "transforms.json"
    p.write_text(json.dumps(data))
    frames = multiview.load_camera_file(p)
    fx = 0.5 * 640 / np.tan(np.deg2rad(60.0) / 2)
    np.testing.assert_allclose(frames[0].intrinsics[0, 0], fx, rtol=1e-6)
    # OpenGL identity pose becomes OpenCV pose with Y and Z flipped.
    np.testing.assert_allclose(
        frames[0].c2w, np.diag([1.0, -1.0, -1.0, 1.0]))


def test_normalize_intrinsics():
    k = np.array([[500.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    kn = multiview.normalize_intrinsics(k, width=640, height=480)
    np.testing.assert_allclose(
        kn, np.array([[500 / 640, 0, 0.5], [0, 400 / 480, 0.5], [0, 0, 1]]))


def test_opengl_to_opencv_roundtrip():
    rng = np.random.default_rng(0)
    c2w = np.eye(4)
    c2w[:3, 3] = rng.normal(size=3)
    out = multiview.opengl_to_opencv_c2w(c2w)
    np.testing.assert_allclose(out[:3, 3], c2w[:3, 3])  # translation kept
    np.testing.assert_allclose(out[:3, 1], -c2w[:3, 1])  # y flipped
    np.testing.assert_allclose(out[:3, 2], -c2w[:3, 2])  # z flipped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run python -m pytest tests/test_multiview_cameras.py -v`
Expected: FAIL / ERROR with `ModuleNotFoundError` or `AttributeError` (module `moge.utils.multiview` does not exist).

- [ ] **Step 3: Implement**

```python
# moge/utils/multiview.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pixi run python -m pytest tests/test_multiview_cameras.py -v`
Expected: 5 PASS. (Also create empty `tests/__init__.py` if pytest has import trouble; prefer no `__init__.py` with rootdir-based discovery — match whatever works first.)

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py tests/
git commit -m "feat: add multiview camera file loading"
```

---

### Task 2: Projection / warping primitives

**Files:**
- Modify: `moge/utils/multiview.py`
- Create: `tests/helpers.py`, `tests/test_multiview_warp.py`

**Interfaces:**
- Consumes: `normalize_intrinsics` (Task 1).
- Produces (all torch, fp32, differentiable, single view per call — no batch dim; H, W may differ per view):
  - `uv_grid(height: int, width: int, device, dtype) -> torch.Tensor  # (H, W, 2), pixel-center uv in [0,1]`
  - `unproject_depth(depth: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor` — depth (H, W), normalized K (3, 3) → camera-space points (H, W, 3).
  - `transform_points(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor` — (…, 3) × (4, 4) homogeneous.
  - `project_points(points: torch.Tensor, intrinsics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` — camera-space (…, 3) → (uv (…, 2) in [0,1], depth (…,)).
  - `sample_map(map_: torch.Tensor, uv: torch.Tensor) -> torch.Tensor` — bilinear `grid_sample` of (H, W) or (H, W, C) at uv in [0,1] (align_corners=False, uv 0..1 → grid −1..1); returns same trailing shape as uv rows.

- [ ] **Step 1: Write test helpers (analytic two-view plane scene) and failing tests**

```python
# tests/helpers.py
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
```

```python
# tests/test_multiview_warp.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run python -m pytest tests/test_multiview_warp.py -v`
Expected: FAIL with `AttributeError: ... has no attribute 'uv_grid'`.

- [ ] **Step 3: Implement (append to `moge/utils/multiview.py`)**

```python
import torch
import torch.nn.functional as F


def uv_grid(
    height: int, width: int, device, dtype
) -> torch.Tensor:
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pixi run python -m pytest tests/test_multiview_warp.py tests/test_multiview_cameras.py -v`
Expected: all PASS. If `test_cross_view_plane_depth_agrees` fails only at pixels near the border, tighten the `valid` margin, not the tolerance.

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py tests/
git commit -m "feat: add differentiable multiview projection primitives"
```

---

### Task 3: Cross-view residuals and consistency energy

**Files:**
- Modify: `moge/utils/multiview.py`
- Create: `tests/test_multiview_energy.py`

**Interfaces:**
- Consumes: Task 2 primitives.
- Produces:
  - `cross_view_residual(depth_a, mask_a, depth_b, mask_b, intrinsics_a, intrinsics_b, cam_a_to_b, tau_occ=0.05) -> tuple[torch.Tensor, torch.Tensor]` — per-pixel-of-a log-depth residual `e = log d_b(sampled) − log d_ab` (H_a, W_a) and validity weight (H_a, W_a) in {0, 1}. `cam_a_to_b` is the (4, 4) transform `w2c_b @ c2w_a`. Occlusion rule: drop where `e < −log(1 + tau_occ)` (a's point lies behind b's surface → occluded, not inconsistent); keep positive and small-negative residuals. Also drop: out-of-frustum (uv outside [0,1] with half-pixel margin), non-positive depths, `mask_b` sampled < 0.5, `mask_a` false, non-finite values.
  - `consistency_energy(depths: list[torch.Tensor], masks: list[torch.Tensor], intrinsics: list[torch.Tensor], c2ws: list[torch.Tensor], huber_delta: float = 0.05) -> torch.Tensor` — scalar: mean Huber(e) over all valid pixels of all ordered pairs (a ≠ b). Returns `depths[0].new_zeros(())` if no pair has valid pixels.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_multiview_energy.py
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
    # An occluder plane at z=2 covers the right half of view a only;
    # view b still sees the z=3 plane there. Those residuals are
    # negative-large for a and must be dropped, not penalized.
    depths, masks, ks, c2ws = _two_view_plane()
    occluded = depths[0].clone()
    occluded[:, W // 2:] *= 2.0 / 3.0  # bring right half to z~2
    res, weight = multiview.cross_view_residual(
        occluded, masks[0], depths[1], masks[1], ks[0], ks[1],
        torch.linalg.inv(c2ws[1]) @ c2ws[0])
    # Occluder pixels see the far plane in b -> e strongly negative
    # (behind test) OR they now project elsewhere; either way the
    # far-right block must carry ~zero weight.
    assert weight[:, W - 8:].float().mean().item() < 0.5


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run python -m pytest tests/test_multiview_energy.py -v`
Expected: FAIL with `AttributeError` (functions not defined).

- [ ] **Step 3: Implement (append to `moge/utils/multiview.py`)**

```python
def cross_view_residual(
    depth_a: torch.Tensor,
    mask_a: torch.Tensor,
    depth_b: torch.Tensor,
    mask_b: torch.Tensor,
    intrinsics_a: torch.Tensor,
    intrinsics_b: torch.Tensor,
    cam_a_to_b: torch.Tensor,
    tau_occ: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-depth reprojection residual of view a against view b.

    For each pixel of a, unprojects with a's calibrated intrinsics,
    transforms into b's camera, projects, and compares the projected
    depth to b's depth sampled at the projected location:
    ``e = log(d_b_sampled) - log(d_ab)``.

    Occlusion rule: a point of `a` lying *behind* b's surface
    (``e < -log(1 + tau_occ)``) is occluded in b, not inconsistent, and
    is dropped. Points in front of b's surface keep their residual.

    Returns:
        residual: (H_a, W_a); zero where invalid.
        weight: (H_a, W_a) float in {0, 1}.
    """
    pts_a = unproject_depth(depth_a, intrinsics_a)
    pts_in_b = transform_points(pts_a, cam_a_to_b)
    uv_b, d_ab = project_points(pts_in_b, intrinsics_b)

    d_b = sample_map(depth_b, uv_b)
    m_b = sample_map(mask_b.float(), uv_b)

    margin_u = 0.5 / depth_b.shape[1]
    margin_v = 0.5 / depth_b.shape[0]
    in_frustum = (
        (uv_b[..., 0] > margin_u) & (uv_b[..., 0] < 1 - margin_u)
        & (uv_b[..., 1] > margin_v) & (uv_b[..., 1] < 1 - margin_v)
        & (d_ab > 1e-6))
    valid = (
        mask_a & in_frustum & (m_b > 0.5)
        & torch.isfinite(d_b) & (d_b > 1e-6)
        & torch.isfinite(depth_a) & (depth_a > 1e-6))

    residual = torch.where(
        valid, torch.log(d_b.clamp_min(1e-9))
        - torch.log(d_ab.clamp_min(1e-9)),
        torch.zeros_like(depth_a))
    not_occluded = residual >= -torch.log1p(torch.tensor(
        tau_occ, device=depth_a.device))
    weight = (valid & not_occluded).float()
    return residual * weight, weight


def consistency_energy(
    depths: list[torch.Tensor],
    masks: list[torch.Tensor],
    intrinsics: list[torch.Tensor],
    c2ws: list[torch.Tensor],
    huber_delta: float = 0.05,
    tau_occ: float = 0.05,
) -> torch.Tensor:
    """Mean robust cross-view log-depth disagreement over all pairs."""
    total = depths[0].new_zeros(())
    count = depths[0].new_zeros(())
    n_views = len(depths)
    w2cs = [torch.linalg.inv(c) for c in c2ws]
    for a in range(n_views):
        for b in range(n_views):
            if a == b:
                continue
            residual, weight = cross_view_residual(
                depths[a], masks[a], depths[b], masks[b],
                intrinsics[a], intrinsics[b], w2cs[b] @ c2ws[a],
                tau_occ=tau_occ)
            abs_r = residual.abs()
            huber = torch.where(
                abs_r <= huber_delta,
                0.5 * residual ** 2,
                huber_delta * (abs_r - 0.5 * huber_delta))
            total = total + (huber * weight).sum()
            count = count + weight.sum()
    if count.item() == 0:
        return depths[0].new_zeros(())
    return total / count
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pixi run python -m pytest tests/test_multiview_energy.py -v`
Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py tests/test_multiview_energy.py
git commit -m "feat: add cross-view consistency energy with occlusion handling"
```

---

### Task 4: `forward_coarse` refactor in `MoGeModelV3`

**Files:**
- Modify: `moge/model/v3.py:113-217` (`forward`)
- Create: `tests/test_v3_forward_coarse.py`

**Interfaces:**
- Produces: `MoGeModel.forward_coarse(image: torch.Tensor, num_tokens: int) -> dict` with keys:
  - `features`: list of 5 feature maps (the refiner uses `features[0]`, shape (B, 1026, base_h, base_w));
  - `raw_coord`: (B, H', W', 3) fp32 at (x/z, y/z, logz), H' = base_h*16;
  - `raw_normal`: (B, 3, H', W') or absent; `raw_mask`: (B, 1, H', W') logits or absent; `metric_scale`: (B,) already `exp`'d, or absent.
- Behavior guarantee: `forward()` output is bit-for-bit unchanged (it is rewritten to call `forward_coarse` internally).

**Regression protocol (no GT needed):** capture reference outputs BEFORE the refactor, compare after.

- [ ] **Step 1: Capture pre-refactor reference (throwaway scratch script)**

Write to the session scratchpad (NOT the repo):

```python
# scratchpad/capture_ref.py
import torch
from moge.model.v3 import MoGeModel

torch.manual_seed(0)
# Tiny random-weight model: config mirrors configs/train/v3.json but
# scaled down is NOT possible without knowing sub-module configs, so
# use the real config with random init on CPU.
import json, pathlib
cfg = json.loads(pathlib.Path("configs/train/v3.json").read_text())["model"]
cfg.pop("class", None) if "class" in cfg else None
model = MoGeModel(**cfg).eval()
torch.manual_seed(1)
image = torch.rand(1, 3, 224, 280)
with torch.inference_mode():
    out = model.forward(image, num_tokens=529, refine_steps=1)
torch.save({k: v for k, v in out.items()}, "scratchpad/ref_forward.pt")
print({k: tuple(v.shape) for k, v in out.items()})
```

Run: `pixi run python scratchpad/capture_ref.py` (adjust cfg unpacking to
whatever `configs/train/v3.json` actually nests — inspect it first; if the
random-init path needs a GPU-only op (`flex_gemm` sparse conv may be
CUDA-only), run this and the comparison on GPU; if no GPU/flex_gemm is
available in the dev env, set `refine_steps=0` for the reference so the
comparison still covers the whole non-refiner path, and additionally
verify `refine_steps>0` equivalence in the Task 8 e2e environment).
Expected: prints shapes, saves `ref_forward.pt`.

- [ ] **Step 2: Refactor `forward` into `forward_coarse` + `forward`**

In `moge/model/v3.py`, replace lines 113–217 with:

```python
    def forward_coarse(
        self,
        image: torch.Tensor,
        num_tokens: Union[int, torch.LongTensor],
    ) -> Dict[str, Any]:
        """Backbone + heads only: coarse factorized map, no refinement.

        Returns a dict with 'features' (list of 5, for the refiner),
        'raw_coord' (B, H', W', 3) fp32 at (x/z, y/z, logz), and, when
        the heads exist, 'raw_normal' (B, 3, H', W'), 'raw_mask'
        (B, 1, H', W') logits, 'metric_scale' (B,).
        """
        batch_size, _, img_h, img_w = image.shape
        device, dtype = image.device, image.dtype

        aspect_ratio = img_w / img_h
        base_h, base_w = (num_tokens / aspect_ratio) ** 0.5, (num_tokens * aspect_ratio) ** 0.5
        if isinstance(base_h, torch.Tensor):
            base_h, base_w = base_h.round().long(), base_w.round().long()
        else:
            base_h, base_w = round(base_h), round(base_w)

        # Backbones encoding
        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        features = [features, None, None, None, None]

        # Concat UVs for aspect ratio input
        for level in range(5):
            uv = normalized_view_plane_uv(width=base_w * 2 ** level, height=base_h * 2 ** level, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            if features[level] is None:
                features[level] = uv
            else:
                features[level] = torch.concat([features[level], uv], dim=1)

        # Shared neck
        neck_features = self.neck(features)

        # Heads decoding
        raw_coord = self.points_head(neck_features)[-1] if hasattr(self, 'points_head') else None
        normal, mask = (
            getattr(self, head)(neck_features)[-1] if hasattr(self, head) else None
            for head in ['normal_head', 'mask_head']
        )
        metric_scale = self.scale_head(cls_token) if hasattr(self, 'scale_head') else None
        if metric_scale is not None:
            metric_scale = metric_scale.squeeze(1).exp()

        out = {'features': features}
        if raw_coord is not None:
            out['raw_coord'] = raw_coord.permute(0, 2, 3, 1).float()
        if normal is not None:
            out['raw_normal'] = normal
        if mask is not None:
            out['raw_mask'] = mask
        if metric_scale is not None:
            out['metric_scale'] = metric_scale
        return out

    def forward(
        self,
        image: torch.Tensor,
        num_tokens: Union[int, torch.LongTensor],
        refine_steps: int = 3,
        refiner_detach_backbone: bool = True,
        return_per_step: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if refine_steps > 0 and not hasattr(self, 'refiner'):
            raise ValueError("Refiner is not enabled but refine_steps > 0.")

        batch_size, _, img_h, img_w = image.shape

        coarse = self.forward_coarse(image, num_tokens)
        features = coarse['features']
        normal = coarse.get('raw_normal', None)
        mask = coarse.get('raw_mask', None)
        metric_scale = coarse.get('metric_scale', None)

        # Refine point map in factorized coordinate space
        coord_per_step: List[torch.Tensor] = []
        coords: Optional[torch.Tensor] = None
        points: Optional[torch.Tensor] = None
        points_per_step: Optional[List[torch.Tensor]] = None
        if 'raw_coord' in coarse:  # BHW3 at (x/z, y/z, logz)
            current_coord = coarse['raw_coord']
            if return_per_step:
                coord_per_step.append(current_coord)

            if refine_steps > 0:
                refiner_feature: torch.Tensor = features[0]

                for _ in range(refine_steps):
                    feature_for_refiner = refiner_feature.detach() if refiner_detach_backbone else refiner_feature
                    refined_logz = self._refine_logz(current_coord.detach(), feature_for_refiner)
                    current_coord = torch.cat([current_coord[..., :2], refined_logz.unsqueeze(-1)], dim=-1)
                    if return_per_step:
                        coord_per_step.append(current_coord)

            coords = torch.stack(coord_per_step, dim=1) if return_per_step else current_coord.unsqueeze(1)

        # Resize and remap outputs
        resize = lambda x, channel_last=False: F.interpolate(
            x.movedim(-1, -3) if channel_last else x,
            (img_h, img_w),
            mode='bilinear',
            align_corners=False,
            antialias=False,
        ).movedim(-3, -1 if channel_last else -3)

        if coords is not None:
            num_point_steps = coords.shape[1]
            coords = resize(coords.flatten(0, 1), channel_last=True)
            coords = coords.unflatten(0, (batch_size, num_point_steps))
            points_all = self._remap_points(coords)
            points = points_all[:, -1]
            if return_per_step:
                points_per_step = list(points_all.unbind(dim=1))

        if normal is not None:
            normal = resize(normal)
            normal = normal.permute(0, 2, 3, 1)
            normal = F.normalize(normal, dim=-1)
        if mask is not None:
            mask = resize(mask)
            mask = mask.squeeze(1).sigmoid()

        return_dict = {
            'points': points,
            'points_per_step': points_per_step,
            'normal': normal,
            'mask': mask,
            'metric_scale': metric_scale,
        }
        return_dict = {k: v for k, v in return_dict.items() if v is not None}

        return return_dict
```

NOTE the one intentional relocation: `metric_scale.squeeze(1).exp()` moves
from `forward` into `forward_coarse` — output value identical. Everything
else is verbatim relocation. Preserve the module's existing style (this
file predates the 80-col rule; match it).

- [ ] **Step 3: Compare against pre-refactor reference**

```python
# scratchpad/compare_ref.py — same model construction and seeds as
# capture_ref.py, then:
ref = torch.load("scratchpad/ref_forward.pt")
with torch.inference_mode():
    out = model.forward(image, num_tokens=529, refine_steps=1)  # same as ref
for k in ref:
    torch.testing.assert_close(out[k], ref[k], rtol=0, atol=0)
print("identical")
```

Run: `pixi run python scratchpad/compare_ref.py`
Expected: prints `identical`. (Seeds must match capture exactly; rebuild
the model with the same `torch.manual_seed(0)` before weights init.)

- [ ] **Step 4: Add a permanent structural test**

```python
# tests/test_v3_forward_coarse.py
"""Structural checks for MoGeModelV3.forward_coarse.

Full-weight equivalence was verified once against a pre-refactor
reference (see plan Task 4); these tests guard the contract cheaply.
"""
import inspect

from moge.model import v3


def test_forward_coarse_exists_with_expected_signature():
    sig = inspect.signature(v3.MoGeModel.forward_coarse)
    assert list(sig.parameters) == ["self", "image", "num_tokens"]


def test_forward_uses_forward_coarse():
    src = inspect.getsource(v3.MoGeModel.forward)
    assert "forward_coarse" in src
```

Run: `pixi run python -m pytest tests/test_v3_forward_coarse.py -v`
Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add moge/model/v3.py tests/test_v3_forward_coarse.py
git commit -m "refactor: extract forward_coarse from MoGeModelV3.forward"
```

---

### Task 5: Gauge mapping and initialization

**Files:**
- Modify: `moge/utils/multiview.py`
- Create: `tests/test_multiview_gauge.py`

**Interfaces:**
- Consumes: `recover_focal_shift` (`moge/utils/geometry_torch.py:118`), Tasks 2–3.
- Produces:
  - `focal_from_intrinsics(intrinsics_norm: torch.Tensor, aspect_ratio: float) -> torch.Tensor` — scalar "MoGe normalized focal" from calibrated normalized fx: inverse of `v3.py:311` (`fx = focal / 2 * (1 + ar**2) ** 0.5 / ar` → `focal = 2 * fx * ar / (1 + ar**2) ** 0.5`).
  - `metric_depth(raw_logz: torch.Tensor, log_scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor` — `exp(log_scale) * (exp(raw_logz) + shift)`, clamped min 1e-6.
  - `init_gauges(model, raw_coords: list, raw_masks: list, intrinsics_norm: list, aspect_ratios: list) -> tuple[list, list]` — per-view `(log_scale, shift)` float tensors. Shift from `recover_focal_shift(affine_points, mask, focal=focal_from_K)` per view (affine points built from raw_coord exactly as `model._remap_points` does — reuse `model._remap_points(raw_coord.unsqueeze(1))[:, -1]`); `log_scale` init from `log(metric_scale)` when the scale head exists else 0.
  - `align_gauges(depth_fn, gauges, ...)` is NOT a separate function — joint (s, t) alignment happens inside `optimize_consistency` (Task 6) by including gauge parameters in the Adam problem. This task only provides mapping + init.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_multiview_gauge.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run python -m pytest tests/test_multiview_gauge.py -v`
Expected: FAIL with `AttributeError`.

- [ ] **Step 3: Implement (append to `moge/utils/multiview.py`)**

```python
from .geometry_torch import recover_focal_shift


def focal_from_intrinsics(
    intrinsics_norm: torch.Tensor, aspect_ratio: float
) -> torch.Tensor:
    """MoGe's scalar 'focal' from normalized fx (inverse of v3.py:311)."""
    fx = intrinsics_norm[0, 0]
    return 2.0 * fx * aspect_ratio / (1.0 + aspect_ratio ** 2) ** 0.5


def metric_depth(
    raw_logz: torch.Tensor,
    log_scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """Maps raw log-depth to metric z-depth: s * (exp(logz) + t)."""
    return (torch.exp(log_scale)
            * (torch.exp(raw_logz) + shift)).clamp_min(1e-6)


def init_gauges(
    model,
    raw_coords: list[torch.Tensor],
    raw_masks: list[torch.Tensor],
    intrinsics_norm: list[torch.Tensor],
    aspect_ratios: list[float],
    metric_scales: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Initializes per-view (log_scale, shift) with the focal pinned.

    Args:
        model: object providing ``_remap_points`` (MoGeModelV3 or stub).
        raw_coords: per view (1, H, W, 3) at (x/z, y/z, logz).
        raw_masks: per view (1, H, W) bool.
        intrinsics_norm: per view (3, 3) normalized calibrated K.
        aspect_ratios: per view W/H of the *input image*.
        metric_scales: per view (1,) exp'd scale from the scale head,
            or None.

    Returns:
        (log_scales, shifts): per-view scalar fp32 tensors.
    """
    log_scales, shifts = [], []
    for idx, raw_coord in enumerate(raw_coords):
        affine_points = model._remap_points(raw_coord)
        focal = focal_from_intrinsics(
            intrinsics_norm[idx], aspect_ratios[idx]
        ).to(affine_points).expand(1)
        _, shift = recover_focal_shift(
            affine_points, raw_masks[idx], focal=focal)
        shifts.append(shift.reshape(()).float())
        if metric_scales is not None and metric_scales[idx] is not None:
            log_scales.append(
                metric_scales[idx].reshape(()).float().log())
        else:
            log_scales.append(torch.zeros(
                (), device=affine_points.device))
    return log_scales, shifts
```

- [ ] **Step 4: Run tests, adjust `_remap_points` call**

Run: `pixi run python -m pytest tests/test_multiview_gauge.py -v`
Expected: PASS. IMPORTANT: first read `moge/model/v2.py` `_remap_points`
to confirm its exact input rank (it may expect a step dimension —
`(B, S, H, W, 3)`); if so, call it as
`model._remap_points(raw_coord.unsqueeze(1))[:, -1]` in `init_gauges`
and make the `_FakeModel` in the test mirror the real signature.
`recover_focal_shift` expects `(B, H, W, 3)` points and `(B, H, W)`
mask — check `moge/utils/geometry_torch.py:118` and adapt shapes.

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py tests/test_multiview_gauge.py
git commit -m "feat: add gauge mapping and per-view gauge initialization"
```

---

### Task 6: Consistency optimization and the outer-loop driver

**Files:**
- Modify: `moge/utils/multiview.py`
- Create: `tests/test_multiview_driver.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 5; `model.forward_coarse` (Task 4), `model._refine_logz` (`v3.py:101`).
- Produces:
  - `optimize_consistency(anchors: list[torch.Tensor], raw_masks: list[torch.Tensor], intrinsics_norm: list[torch.Tensor], c2ws: list[torch.Tensor], log_scales: list[torch.Tensor], shifts: list[torch.Tensor], steps: int = 15, lr: float = 5e-3, mu: float = 1.0, huber_delta: float = 0.05, tau_occ: float = 0.05, gauges_only: bool = False) -> tuple[list, list, list]` — returns updated `(raw_logzs, log_scales, shifts)`. Variables: per-view residual field `r` (zero-init, same shape as `raw_logz`), per-view `log_scale`, `shift`. Objective: `consistency_energy(metric_depth(anchor + r, log_scale, shift), ...) + mu * mean(r**2)` (anchor = SSR output of this outer iteration; the prior is on `r` directly). Runs under `torch.enable_grad()` (driver is called inside `torch.inference_mode()`-free context — see driver note).
  - `refine_multiview(model, images: list[torch.Tensor], intrinsics: list[np.ndarray], c2ws: list[np.ndarray], num_tokens: int = 3600, refine_steps: int = 5, consistency_steps: int = 15, mu: float = 1.0, polish: bool = True, use_fp16: bool = False) -> dict` — the driver. Returns dict with per-view lists: `depth` (H, W input res, metric/world-consistent), `points_world` (H, W, 3), `mask` (H, W bool), `normal` (H, W, 3, if head present), `intrinsics_norm` (3, 3), plus `log_scales`, `shifts`.

Driver algorithm (docstring-level, implement exactly):

```
1. Per view i: coarse_i = model.forward_coarse(image_i[None], num_tokens)
   (backbone may autocast fp16 when use_fp16; raw_coord is fp32).
   raw_mask_i = sigmoid(raw_mask logits) > 0.5 at token-grid res.
2. init_gauges(...) -> (log_scales, shifts).  [Task 5]
3. Gauge-only alignment: optimize_consistency(..., steps=50,
   optimize_gauges=True) with r frozen (implementation detail: pass
   mu=inf semantics by simply not creating r variables when a
   `gauges_only=True` flag is set — add that flag).
4. Outer loop, refine_steps times:
   a. SSR: for each view, refined_logz_i = model._refine_logz(
      current_coord_i, coarse_i['features'][0])   # no_grad
      current_coord_i = cat([current_coord_i[..., :2], refined_logz_i])
   b. Consistency: (raw_logzs, log_scales, shifts) =
      optimize_consistency(anchors=[refined_logz_i ...], ...)
      current_coord_i[..., 2] = updated raw_logz_i  # exact back-map:
      # the residual lives on raw logz, so no s/t inversion is needed.
5. If polish: polish pass (Task 7).
6. Upsample each view's logz to input resolution with F.interpolate
   (bilinear, align_corners=False, matching v3.py:181-187), rebuild:
   depth_i = metric_depth(logz_full_i, log_scale_i, shift_i)
   points_world_i = transform_points(
       unproject_depth(depth_i, K_norm_i), c2w_i)
   mask upsampled with bilinear + >0.5 threshold; normal as in
   v3.py:198-201.
```

Precision note: the whole driver runs WITHOUT `torch.inference_mode()`
(consistency needs autograd). Wrap SSR calls in `torch.no_grad()`. Decorate
nothing; the CLI wraps what it can.

- [ ] **Step 1: Write the failing driver test (stub model, CPU, no download)**

```python
# tests/test_multiview_driver.py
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
        uv = multiview.uv_grid(hh, ww, d.device, torch.float32)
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
```

NOTE for the implementer: the stub's `forward_coarse` returns token-grid
maps at the full stub resolution (64×64 with `num_tokens=16` → base 4×4,
H' = 64). Keep the driver's resolution math general: token grid is
`raw_coord.shape[1:3]`, never recomputed from the image.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pixi run python -m pytest tests/test_multiview_driver.py -v`
Expected: FAIL with `AttributeError: ... 'refine_multiview'`.

- [ ] **Step 3: Implement `optimize_consistency` and `refine_multiview`**

Append to `moge/utils/multiview.py` (structure below; flesh out following
the driver algorithm block above — every step of that block is normative):

```python
def optimize_consistency(
    anchors: list[torch.Tensor],
    raw_masks: list[torch.Tensor],
    intrinsics_norm: list[torch.Tensor],
    c2ws: list[torch.Tensor],
    log_scales: list[torch.Tensor],
    shifts: list[torch.Tensor],
    steps: int = 15,
    lr: float = 5e-3,
    mu: float = 1.0,
    huber_delta: float = 0.05,
    tau_occ: float = 0.05,
    gauges_only: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Adam consistency projection around SSR anchors.

    Variables: per-view residual fields r (unless gauges_only) and
    per-view (log_scale, shift). Objective:
    consistency_energy(metric_depth(anchor + r, s, t)) + mu * mean(r^2).

    Returns updated (raw_logzs = anchor + r, log_scales, shifts), all
    detached.
    """
    n_views = len(anchors)
    residuals = [
        torch.zeros_like(a, requires_grad=not gauges_only)
        for a in anchors]
    log_scales = [s.clone().requires_grad_(True) for s in log_scales]
    shifts = [t.clone().requires_grad_(True) for t in shifts]
    params = log_scales + shifts + (
        [] if gauges_only else residuals)
    optimizer = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        depths = [
            metric_depth(anchors[i] + residuals[i],
                         log_scales[i], shifts[i])
            for i in range(n_views)]
        energy = consistency_energy(
            depths, raw_masks, intrinsics_norm, c2ws,
            huber_delta=huber_delta, tau_occ=tau_occ)
        prior = sum((r ** 2).mean() for r in residuals)
        loss = energy + mu * prior
        loss.backward()
        optimizer.step()
    return (
        [(anchors[i] + residuals[i]).detach() for i in range(n_views)],
        [s.detach() for s in log_scales],
        [t.detach() for t in shifts],
    )
```

`refine_multiview` implements the numbered driver algorithm verbatim.
Key implementation constraints:
- fp32 for `raw_coord`, all consistency math, and `_refine_logz` inputs.
- SSR calls inside `torch.no_grad()`; consistency inside default grad
  mode. Never `torch.inference_mode()` anywhere in this function.
- Views processed sequentially through `forward_coarse` (memory).
- Warn via `warnings.warn` and skip consistency when
  `consistency_energy` returns exactly 0 with zero valid count (expose
  the count: give `consistency_energy` an optional
  `return_count: bool = False` argument, or compute a one-off validity
  count in the driver via `cross_view_residual` — implementer's choice,
  keep it simple).
- Normal/mask/final resize mirror `v3.py:181-204`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pixi run python -m pytest tests/test_multiview_driver.py -v`
Expected: 2 PASS. If `test_refine_multiview_improves_consistency` is
flaky, raise `consistency_steps` in the test (not the tolerance) — with
mu=1.0 and lr=5e-3, 25 steps on a plane scene converges reliably.

- [ ] **Step 5: Run the full unit suite and commit**

Run: `pixi run python -m pytest tests/ -v -m "not e2e"`
Expected: all PASS.

```bash
git add moge/utils/multiview.py tests/test_multiview_driver.py
git commit -m "feat: add multiview SSR outer loop with consistency projection"
```

---

### Task 7: Gradient-domain polish

**Files:**
- Modify: `moge/utils/multiview.py`
- Modify: `tests/test_multiview_driver.py` (add tests)

**Interfaces:**
- Consumes: Tasks 2, 3, 6.
- Produces:
  - `polish_depths(raw_logzs, raw_masks, intrinsics_norm, c2ws, log_scales, shifts, steps: int = 100, lr: float = 2e-3, lambda_grad: float = 2.0, huber_delta: float = 0.05, tau_occ: float = 0.05) -> list[torch.Tensor]` — returns polished raw_logzs. Objective: `consistency_energy(...) + lambda_grad * grad_preservation(raw_logzs, references)` where `grad_preservation` matches spatial forward-differences of log-depth to the pre-polish reference: `mean(|∇x(ζ − ζ_ref)|² + |∇y(ζ − ζ_ref)|²)` over pixels whose finite-difference stencils stay inside the mask. Gauges frozen (values already settled in Task 6). Called by `refine_multiview` when `polish=True`, between steps 4 and 6 of the driver algorithm.
  - `grad_preservation(logz: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor` — pure, exported for testing.

- [ ] **Step 1: Write the failing tests (append to `tests/test_multiview_driver.py`)**

```python
def test_grad_preservation_zero_on_value_offset():
    # A constant offset changes values but not gradients: term == 0.
    torch.manual_seed(0)
    ref = torch.rand(16, 16)
    mask = torch.ones(16, 16, dtype=bool)
    e = multiview.grad_preservation(ref + 0.3, ref, mask)
    assert e.item() < 1e-10


def test_grad_preservation_positive_on_smoothing():
    torch.manual_seed(0)
    ref = torch.rand(16, 16)
    mask = torch.ones(16, 16, dtype=bool)
    smoothed = torch.full_like(ref, ref.mean())
    assert multiview.grad_preservation(smoothed, ref, mask).item() > 1e-3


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
    polished = multiview.polish_depths(
        logzs, masks, k, c, zeros, zeros, steps=150)
    after = multiview.consistency_energy(
        [z.exp() for z in polished], masks, k, c)
    assert after.item() < before.item()
```

(Note: with `log_scales = shifts = 0`, `metric_depth(logz, 0, 0) =
exp(logz) + 0` — make `polish_depths` use `metric_depth` so the same
gauge path is exercised.)

- [ ] **Step 2: Run to verify failure**

Run: `pixi run python -m pytest tests/test_multiview_driver.py -v -k "polish or grad_pres"`
Expected: FAIL with `AttributeError`.

- [ ] **Step 3: Implement (append to `moge/utils/multiview.py`)**

```python
def grad_preservation(
    logz: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Penalizes deviation of spatial log-depth gradients from a ref."""
    diff = logz - ref
    gx = diff[:, 1:] - diff[:, :-1]
    gy = diff[1:, :] - diff[:-1, :]
    mx = (mask[:, 1:] & mask[:, :-1]).float()
    my = (mask[1:, :] & mask[:-1, :]).float()
    denom = (mx.sum() + my.sum()).clamp_min(1.0)
    return ((gx ** 2 * mx).sum() + (gy ** 2 * my).sum()) / denom


def polish_depths(
    raw_logzs: list[torch.Tensor],
    raw_masks: list[torch.Tensor],
    intrinsics_norm: list[torch.Tensor],
    c2ws: list[torch.Tensor],
    log_scales: list[torch.Tensor],
    shifts: list[torch.Tensor],
    steps: int = 100,
    lr: float = 2e-3,
    lambda_grad: float = 2.0,
    huber_delta: float = 0.05,
    tau_occ: float = 0.05,
) -> list[torch.Tensor]:
    """Gradient-domain final polish: consistency + detail preservation.

    Unlike optimize_consistency, values are free to move (no value
    anchor); only the *spatial gradients* of log-depth are anchored,
    so cross-view agreement can be reached without flattening the
    fine detail recovered by SSR. Gauges are frozen.
    """
    references = [z.detach().clone() for z in raw_logzs]
    variables = [z.detach().clone().requires_grad_(True)
                 for z in raw_logzs]
    optimizer = torch.optim.Adam(variables, lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        depths = [
            metric_depth(variables[i], log_scales[i], shifts[i])
            for i in range(len(variables))]
        energy = consistency_energy(
            depths, raw_masks, intrinsics_norm, c2ws,
            huber_delta=huber_delta, tau_occ=tau_occ)
        detail = sum(
            grad_preservation(variables[i], references[i], raw_masks[i])
            for i in range(len(variables)))
        (energy + lambda_grad * detail).backward()
        optimizer.step()
    return [v.detach() for v in variables]
```

Wire into `refine_multiview`: after the outer loop, when `polish=True`,
replace each view's `current_coord[..., 2]` with the polished logz.

- [ ] **Step 4: Run tests**

Run: `pixi run python -m pytest tests/ -v -m "not e2e"`
Expected: all PASS (including the two driver tests from Task 6 — polish
default True in the driver, but Task 6 tests pass `polish=False`).

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py tests/test_multiview_driver.py
git commit -m "feat: add gradient-domain multiview polish"
```

---

### Task 8: CLI, PLY export, command registration

**Files:**
- Modify: `moge/utils/multiview.py` (add `save_ply`)
- Create: `moge/scripts/infer_multiview.py`
- Modify: `moge/scripts/cli.py:16-22`

**Interfaces:**
- Consumes: `load_camera_file`, `refine_multiview`, `save_ply`.
- Produces:
  - `save_ply(path, points: np.ndarray, colors: np.ndarray | None) -> None` — binary-little-endian PLY, points (N, 3) float32, colors (N, 3) uint8 optional. Pure numpy, ~30 lines, no new dependency.
  - CLI: `moge infer_multiview --input DIR --cameras FILE --output DIR [--version v3] [--pretrained NAME] [--refine_steps 5] [--consistency_steps 15] [--mu 1.0] [--no-polish] [--resolution_level 9] [--fp16] [--device cuda]`.

CLI behavior:
1. Load frames via `load_camera_file`; resolve each `frame.file` relative to `--input`; missing image file → `click.UsageError` naming it.
2. Load model exactly as `moge/scripts/infer.py` does (`import_model_class_by_version(version).from_pretrained(...)`, default pretrained `Ruicheng/moge-3-vitl` for v3 — copy the defaults table from `moge/scripts/infer.py:82-87`).
3. `num_tokens` from `resolution_level` exactly as `v3.py:271-273`.
4. Call `refine_multiview`.
5. Write per view into `--output/<stem>/`: `depth.exr` (fp32, cv2 with `OPENCV_IO_ENABLE_OPENEXR` — same pattern as `moge/scripts/infer.py` output section; read that file and mirror its I/O helpers from `moge/utils/io.py`), `mask.png`, `points.ply` (that view's world points, masked). Plus `--output/fused.ply` (all views concatenated, masked, with RGB colors sampled from each image).
6. Also write `--output/cameras_used.json` echoing the parsed cameras (debug/repro aid).

- [ ] **Step 1: Write the failing test for `save_ply`**

```python
# append to tests/test_multiview_cameras.py
def test_save_ply_roundtrip(tmp_path):
    import numpy as np
    from moge.utils import multiview
    pts = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
    colors = np.random.default_rng(1).integers(
        0, 255, size=(100, 3)).astype(np.uint8)
    path = tmp_path / "out.ply"
    multiview.save_ply(path, pts, colors)
    text = path.read_bytes()
    assert b"element vertex 100" in text
    assert b"property float x" in text
    assert b"property uchar red" in text
```

- [ ] **Step 2: Run to verify failure, implement `save_ply`**

```python
def save_ply(
    path, points: "np.ndarray", colors: "np.ndarray | None" = None
) -> None:
    """Writes a binary little-endian PLY point cloud."""
    points = np.ascontiguousarray(points, dtype="<f4")
    n = len(points)
    header = ["ply", "format binary_little_endian 1.0",
              f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        colors = np.ascontiguousarray(colors, dtype=np.uint8)
        header += ["property uchar red", "property uchar green",
                   "property uchar blue"]
    header.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        if colors is None:
            f.write(points.tobytes())
        else:
            record = np.zeros(
                n, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            record["xyz"], record["rgb"] = points, colors
            f.write(record.tobytes())
```

Run: `pixi run python -m pytest tests/test_multiview_cameras.py -v`
Expected: PASS.

- [ ] **Step 3: Write the CLI**

Read `moge/scripts/infer.py` FIRST and mirror its structure (click
options style, model loading, EXR/depth writing via `moge/utils/io.py`
helpers, `while (num_tokens...)` if any). Skeleton:

```python
# moge/scripts/infer_multiview.py
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from pathlib import Path
import sys
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
import json

import click


@click.command(help='Multiview-consistent MoGe-3 inference with '
                    'calibrated cameras (training-free).')
@click.option('--input', 'input_dir', type=click.Path(exists=True),
              required=True, help='Folder containing the input images.')
@click.option('--cameras', 'cameras_path', type=click.Path(exists=True),
              required=True,
              help='Camera JSON (simple OpenCV format or transforms.json).')
@click.option('--output', 'output_dir', type=click.Path(), required=True)
@click.option('--version', 'model_version', type=click.Choice(['v3']),
              default='v3')
@click.option('--pretrained', 'pretrained_name', type=str, default=None)
@click.option('--device', 'device_name', type=str, default='cuda')
@click.option('--resolution_level', type=int, default=9)
@click.option('--refine_steps', type=int, default=5)
@click.option('--consistency_steps', type=int, default=15)
@click.option('--mu', type=float, default=1.0)
@click.option('--no-polish', 'no_polish', is_flag=True, default=False)
@click.option('--fp16', 'use_fp16', is_flag=True, default=False)
def main(input_dir, cameras_path, output_dir, model_version,
         pretrained_name, device_name, resolution_level, refine_steps,
         consistency_steps, mu, no_polish, use_fp16):
    import cv2
    import numpy as np
    import torch
    from moge.model import import_model_class_by_version
    from moge.utils import multiview
    # ... (mirror infer.py: default pretrained table, model load, eval)
    frames = multiview.load_camera_file(cameras_path)
    images, intrinsics, c2ws = [], [], []
    for frame in frames:
        img_path = Path(input_dir) / frame.file
        if not img_path.exists():
            raise click.UsageError(f'Image not found: {img_path}')
        image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        images.append(torch.tensor(
            image / 255.0, dtype=torch.float32,
            device=device_name).permute(2, 0, 1))
        intrinsics.append(frame.intrinsics)
        c2ws.append(frame.c2w)
    # num_tokens from resolution_level as v3.py:271-273
    # out = multiview.refine_multiview(model, images, intrinsics, c2ws,
    #     num_tokens=..., refine_steps=..., consistency_steps=...,
    #     mu=..., polish=not no_polish, use_fp16=use_fp16)
    # ... write per-view depth.exr / mask.png / points.ply, fused.ply,
    #     cameras_used.json (see CLI behavior list in the plan)


if __name__ == '__main__':
    main()
```

Register in `moge/scripts/cli.py`: add `infer_multiview` to the import
at line 16 and `cli.add_command(infer_multiview.main,
name='infer_multiview')` alongside the others.

- [ ] **Step 4: Smoke-test the CLI wiring (no GPU model run)**

Run: `pixi run python -m moge.scripts.cli infer_multiview --help`
Expected: help text with all options. Then run with a bogus cameras file
to check the error path:
`pixi run python -m moge.scripts.cli infer_multiview --input example_images --cameras pyproject.toml --output scratchpad/x`
Expected: clean `ValueError`/UsageError about the camera file, not a
traceback from deep inside.

- [ ] **Step 5: Commit**

```bash
git add moge/utils/multiview.py moge/scripts/infer_multiview.py moge/scripts/cli.py tests/test_multiview_cameras.py
git commit -m "feat: add infer_multiview CLI with PLY export"
```

---

### Task 9: Synthetic test set and end-to-end validation

**Files:**
- Create: `tests/render_testset.py`, `tests/test_e2e_multiview.py`
- Modify: `pyproject.toml` (add `[tool.pytest.ini_options]` marker `e2e` if a pytest config doesn't exist; otherwise the repo's existing config file)

**Interfaces:**
- Consumes: everything.
- Produces: `tests/render_testset.py` importable module with `render_testset(out_dir: Path, n_views: int = 4, width: int = 640, height: int = 480) -> None` writing `view_00.png ... view_03.png`, `cameras.json` (simple format), `gt_depth_00.npy ...`.

Renderer: open3d `RaycastingScene` (add as test-only dep: `pixi add open3d` — if the pixi env rejects it, `pip install open3d` into the env and note it in the test's skip message). Scene: textured-ish composition on a ground plane — a checkerboard-colored box, a sphere, and a cylinder (vertex colors via `o3d.geometry.TriangleMesh.create_*` + per-vertex checker pattern), lambertian shading from GT normals with two directional lights, gamma applied. Cameras: 4 poses on a 30° arc looking at the object center (`helpers.look_at_c2w`), fx=fy=580, centered principal point. GT depth from `RaycastingScene.cast_rays` `t_hit` **converted to z-depth** (`t_hit * ray_z_component_in_camera`, since `t_hit` is along-ray distance).

- [ ] **Step 1: Write `render_testset.py`, generate, eyeball**

Implementation notes (the module is straightforward open3d usage — no
test for the renderer itself beyond the e2e using it):
- rays via `o3d.t.geometry.RaycastingScene.create_rays_pinhole(
  intrinsic_matrix, extrinsic_matrix (w2c), width, height)`;
- shading: `color * max(0, n·l1) * 0.7 + color * max(0, n·l2) * 0.3
  + 0.15 ambient`, clip to [0,1], `** (1/2.2)`;
- background: light-gray gradient (avoid pure white — MoGe's sky/mask
  head may cut it; the GT depth there is inf and masked anyway);
- write cameras.json in the Task 1 simple format.

Run: `pixi run python -c "from tests.render_testset import render_testset; from pathlib import Path; render_testset(Path('scratchpad/testset'))"`
Then send one rendered view + a GT depth visualization to the user for a
sanity look (SendUserFile). Expected: recognizable shaded objects.

- [ ] **Step 2: Write the e2e test**

```python
# tests/test_e2e_multiview.py
"""End-to-end: real MoGe-3 weights on a synthetic calibrated testset.

Requires: GPU + flex_gemm + network (first run downloads
Ruicheng/moge-3-vitl). Run explicitly:
    pixi run python -m pytest tests/test_e2e_multiview.py -v -m e2e
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.e2e

o3d = pytest.importorskip("open3d")
if not torch.cuda.is_available():
    pytest.skip("e2e needs CUDA", allow_module_level=True)


@pytest.fixture(scope="module")
def testset(tmp_path_factory):
    from tests.render_testset import render_testset
    out = tmp_path_factory.mktemp("mv_testset")
    render_testset(out, n_views=4)
    return out


@pytest.fixture(scope="module")
def model():
    from moge.model import import_model_class_by_version
    cls = import_model_class_by_version("v3")
    return cls.from_pretrained("Ruicheng/moge-3-vitl").cuda().eval()


def _load(testset):
    import cv2
    from moge.utils import multiview
    frames = multiview.load_camera_file(testset / "cameras.json")
    images, ks, c2ws, gts = [], [], [], []
    for i, frame in enumerate(frames):
        img = cv2.cvtColor(
            cv2.imread(str(testset / frame.file)), cv2.COLOR_BGR2RGB)
        images.append(torch.tensor(
            img / 255.0, dtype=torch.float32, device="cuda"
        ).permute(2, 0, 1))
        ks.append(frame.intrinsics)
        c2ws.append(frame.c2w)
        gts.append(np.load(testset / f"gt_depth_{i:02d}.npy"))
    return images, ks, c2ws, gts


def _absrel(pred, gt, mask):
    pred, gt = pred[mask], gt[mask]
    # Median-align scale (gauge-free comparison).
    pred = pred * np.median(gt) / np.median(pred)
    return float(np.mean(np.abs(pred - gt) / gt))


def _consistency(depths, masks, ks, c2ws, width, height):
    from moge.utils import multiview
    k = [torch.as_tensor(
        multiview.normalize_intrinsics(kk, width, height),
        dtype=torch.float32, device=depths[0].device) for kk in ks]
    c = [torch.as_tensor(cc, dtype=torch.float32,
                         device=depths[0].device) for cc in c2ws]
    return multiview.consistency_energy(depths, masks, k, c).item()


def test_multiview_beats_single_view(testset, model):
    from moge.utils import multiview
    images, ks, c2ws, gts = _load(testset)
    height, width = gts[0].shape

    # Baseline: independent stock inference per view (fov_x pinned).
    base_depths, base_masks = [], []
    for img, k in zip(images, ks):
        fov_x = np.rad2deg(2 * np.arctan(width / (2 * k[0, 0])))
        out = model.infer(img, fov_x=fov_x, refine_steps=3)
        base_depths.append(out["depth"].float())
        base_masks.append(out["mask"])

    out = multiview.refine_multiview(
        model, images, ks, c2ws, refine_steps=5,
        consistency_steps=15, polish=True)

    cons_base = _consistency(
        base_depths, base_masks, ks, c2ws, width, height)
    cons_mv = _consistency(
        out["depth"], out["mask"], ks, c2ws, width, height)
    assert cons_mv < cons_base, (
        f"consistency {cons_mv:.5f} !< baseline {cons_base:.5f}")

    absrel_base, absrel_mv = [], []
    for i in range(len(images)):
        gt_mask = np.isfinite(gts[i]) & (gts[i] > 0)
        pm = out["mask"][i].cpu().numpy() & gt_mask
        bm = base_masks[i].cpu().numpy() & gt_mask
        absrel_mv.append(_absrel(
            out["depth"][i].cpu().numpy(), gts[i], pm))
        absrel_base.append(_absrel(
            base_depths[i].cpu().numpy(), gts[i], bm))
    # Multiview must not degrade depth accuracy (10% slack), and
    # should usually improve it.
    assert np.mean(absrel_mv) < np.mean(absrel_base) * 1.10, (
        f"AbsRel mv {np.mean(absrel_mv):.4f} vs "
        f"base {np.mean(absrel_base):.4f}")
    print(f"AbsRel: base {np.mean(absrel_base):.4f} "
          f"-> mv {np.mean(absrel_mv):.4f}; "
          f"consistency: {cons_base:.5f} -> {cons_mv:.5f}")
```

Register the marker (in `pyproject.toml` if no pytest config exists):

```toml
[tool.pytest.ini_options]
markers = ["e2e: needs GPU, network, open3d"]
addopts = "-m 'not e2e'"
```

(`addopts` keeps plain `pytest` runs unit-only; e2e runs use `-m e2e`
which overrides it.)

- [ ] **Step 3: Run the e2e test**

Run: `pixi run python -m pytest tests/test_e2e_multiview.py -v -m e2e -s`
Expected: PASS with printed metrics. This is the plan's overall success
criterion:
- cross-view consistency drops vs. stock per-view inference, AND
- mean AbsRel does not degrade (and typically improves).

If consistency does NOT drop: debug order — (1) verify gauge init
(visualize both fused clouds with `save_ply`, misaligned shells mean
gauge bug), (2) check occlusion filter isn't dropping everything
(log the mean weight), (3) reduce `mu` to 0.5, raise
`consistency_steps` to 30. If AbsRel degrades >10%: `lambda_grad` up
(3.0), `consistency_steps` down. Tune on this testset only; record final
defaults in the function signatures.

- [ ] **Step 4: Run the CLI end-to-end on the same testset**

```bash
pixi run python -m moge.scripts.cli infer_multiview \
  --input scratchpad/testset --cameras scratchpad/testset/cameras.json \
  --output scratchpad/mv_out
```

Expected: per-view dirs + `fused.ply`. Open `fused.ply` count > 0; send
`fused.ply` screenshot or the file to the user for visual sign-off
(no view-to-view shell doubling).

- [ ] **Step 5: Full suite + commit**

Run: `pixi run python -m pytest tests/ -v` (unit) — all PASS.

```bash
git add tests/ pyproject.toml
git commit -m "test: add synthetic multiview testset and e2e validation"
```

---

## Final checklist (verification-before-completion)

- [ ] `pixi run python -m pytest tests/ -v` → all unit tests pass.
- [ ] e2e test passed on GPU with real weights; metrics printed and reported to the user (consistency ↓, AbsRel not degraded).
- [ ] `moge infer_multiview --help` works; full CLI run produced `fused.ply`.
- [ ] Stock single-view path unaffected: `pixi run python -m moge.scripts.cli infer --help` still works, and Task 4's equivalence evidence is on record.
- [ ] Spec deviations (gauge init via existing solver; gradient-domain polish instead of scipy lsmr) surfaced to the user.
