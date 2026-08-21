"""Training-free multiview refinement utilities for MoGe-3.

Camera convention: OpenCV (x right, y down, z forward); ``c2w`` maps
camera coordinates to world coordinates. Intrinsics are pixel-unit 3x3
matrices at I/O boundaries and normalized (divided by image size)
internally.
"""
from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import geometry_torch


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


def save_ply(
    path: str | Path,
    points: np.ndarray,
    colors: np.ndarray | None = None,
) -> None:
    """Writes a binary little-endian PLY point cloud.

    Args:
        path: destination file.
        points: (N, 3) coordinates.
        colors: optional (N, 3) uint8 RGB.
    """
    points = np.ascontiguousarray(points, dtype="<f4")
    n_points = len(points)
    header = ["ply", "format binary_little_endian 1.0",
              f"element vertex {n_points}",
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
                n_points, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            record["xyz"], record["rgb"] = points, colors
            f.write(record.tobytes())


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
    return_count: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mean robust cross-view log-depth disagreement over all pairs.

    Args:
        depths: per view (H, W) metric z-depth.
        masks: per view (H, W) bool validity.
        intrinsics: per view (3, 3) normalized intrinsics.
        c2ws: per view (4, 4) OpenCV camera-to-world.
        huber_delta: Huber transition point on the log residual.
        tau_occ: relative occlusion tolerance.
        return_count: if True, also return the number of valid pixels.

    Returns:
        The scalar energy, or ``(energy, valid_count)``.
    """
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
    energy = (depths[0].new_zeros(()) if count.item() == 0
              else total / count)
    return (energy, count) if return_count else energy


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
        _, shift = geometry_torch.recover_focal_shift(
            affine_points, raw_masks[idx], focal=focal)
        shifts.append(shift.reshape(()).float())
        if metric_scales is not None and metric_scales[idx] is not None:
            log_scales.append(
                metric_scales[idx].reshape(()).float().log())
        else:
            log_scales.append(torch.zeros(
                (), device=affine_points.device))
    return log_scales, shifts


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

    Variables: per-view raw log-depth residual fields r (unless
    ``gauges_only``) and per-view (log_scale, shift). Objective:
    ``consistency_energy(metric_depth(anchor + r, s, t)) +
    mu * mean(r^2)``.

    Returns:
        Updated ``(raw_logzs = anchor + r, log_scales, shifts)``, all
        detached.
    """
    n_views = len(anchors)
    residuals = [
        torch.zeros_like(a, requires_grad=not gauges_only)
        for a in anchors]
    log_scales = [s.clone().requires_grad_(True) for s in log_scales]
    shifts = [t.clone().requires_grad_(True) for t in shifts]
    params = log_scales + shifts + ([] if gauges_only else residuals)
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
        loss = energy
        if not gauges_only:
            loss = loss + mu * sum((r ** 2).mean() for r in residuals)
        loss.backward()
        optimizer.step()
    return (
        [(anchors[i] + residuals[i]).detach() for i in range(n_views)],
        [s.detach() for s in log_scales],
        [t.detach() for t in shifts],
    )


def deformation_field(
    handles: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Bilinearly interpolates a coarse handle grid to (H, W).

    Args:
        handles: (gh, gw) control values, placed at the corners of the
            output extent.
        height: output height.
        width: output width.

    Returns:
        (H, W) field.
    """
    if handles.shape == (1, 1):
        return handles.expand(height, width)
    return F.interpolate(
        handles[None, None], (height, width), mode="bilinear",
        align_corners=True)[0, 0]


def _handle_smoothness(handles: torch.Tensor) -> torch.Tensor:
    """Mean squared difference between neighbouring handles."""
    terms = []
    if handles.shape[0] > 1:
        terms.append(((handles[1:] - handles[:-1]) ** 2).mean())
    if handles.shape[1] > 1:
        terms.append(((handles[:, 1:] - handles[:, :-1]) ** 2).mean())
    if not terms:
        return handles.new_zeros(())
    return sum(terms)


def polish_depths(
    raw_logzs: list[torch.Tensor],
    raw_masks: list[torch.Tensor],
    intrinsics_norm: list[torch.Tensor],
    c2ws: list[torch.Tensor],
    log_scales: list[torch.Tensor],
    shifts: list[torch.Tensor],
    grid_schedule: tuple[tuple[int, int], ...] = (
        (1, 1), (5, 7), (9, 12), (17, 24)),
    steps: int = 100,
    lr: float = 2e-2,
    lambda_smooth: float = 1.0,
    huber_delta: float = 0.05,
    tau_occ: float = 0.05,
) -> list[torch.Tensor]:
    """Final polish over a coarse per-view log-depth deformation field.

    The only variables are per-view handle grids added to the SSR log-
    depth, bilinearly interpolated to full resolution and refined coarse
    to fine. A free per-pixel correction would drift towards cross-view
    consensus and blur the detail SSR recovered; a low-dimensional
    deformation cannot distort structure within a grid cell, so the fine
    detail survives by construction. Gauges are frozen.

    Args:
        raw_logzs: per view (H, W) raw log-depth to polish.
        raw_masks: per view (H, W) bool validity.
        intrinsics_norm: per view (3, 3) normalized intrinsics.
        c2ws: per view (4, 4) camera-to-world.
        log_scales: per view frozen log metric scale.
        shifts: per view frozen z shift.
        grid_schedule: handle grid sizes, coarse to fine; each level is
            initialized from the previous one. Grid resolution trades
            cross-view consistency against per-view accuracy; the
            default stops where accuracy still matches single-view
            inference.
        steps: Adam iterations per level.
        lr: Adam learning rate on the handles.
        lambda_smooth: weight of the handle smoothness penalty.
        huber_delta: Huber transition point on the log residual.
        tau_occ: relative occlusion tolerance.

    Returns:
        Per-view polished raw log-depth maps, detached.
    """
    references = [z.detach().clone() for z in raw_logzs]
    handles = [z.new_zeros((1, 1)) for z in references]
    for grid_height, grid_width in grid_schedule:
        handles = [
            deformation_field(h, grid_height, grid_width)
            .detach().clone().requires_grad_(True) for h in handles]
        optimizer = torch.optim.Adam(handles, lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            depths = [
                metric_depth(
                    references[i] + deformation_field(
                        handles[i], *references[i].shape),
                    log_scales[i], shifts[i])
                for i in range(len(references))]
            energy = consistency_energy(
                depths, raw_masks, intrinsics_norm, c2ws,
                huber_delta=huber_delta, tau_occ=tau_occ)
            smoothness = sum(_handle_smoothness(h) for h in handles)
            (energy + lambda_smooth * smoothness).backward()
            optimizer.step()
    return [
        (references[i] + deformation_field(
            handles[i], *references[i].shape)).detach()
        for i in range(len(references))]


def refine_multiview(
    model,
    images: list[torch.Tensor],
    intrinsics: list[np.ndarray],
    c2ws: list[np.ndarray],
    num_tokens: int = 3600,
    refine_steps: int = 5,
    consistency_steps: int = 15,
    mu: float = 1.0,
    polish: bool = True,
    use_fp16: bool = False,
) -> dict:
    """Refines N calibrated views into mutually consistent depth maps.

    Alternates MoGe-3's native sparse refinement step with a
    differentiable cross-view consistency projection, then optionally a
    gradient-domain polish. Model weights are never modified.

    Args:
        model: a MoGe-3 model exposing ``forward_coarse``,
            ``_refine_logz`` and ``_remap_points``.
        images: per view (3, H, W) RGB in [0, 1].
        intrinsics: per view (3, 3) pixel-unit intrinsics.
        c2ws: per view (4, 4) OpenCV camera-to-world.
        num_tokens: number of base ViT tokens per view.
        refine_steps: outer SSR/consistency alternations.
        consistency_steps: Adam iterations per consistency step.
        mu: weight of the prior anchoring residuals to the SSR output.
        polish: run the final gradient-domain polish.
        use_fp16: run the backbone under fp16 autocast.

    Returns:
        Dict of per-view lists at input resolution: ``depth`` (H, W),
        ``points_world`` (H, W, 3), ``mask`` (H, W) bool, ``normal``
        (H, W, 3) when the head exists, plus ``intrinsics_norm``,
        ``log_scales`` and ``shifts``.
    """
    device = images[0].device
    n_views = len(images)

    raw_coords, raw_masks, features, normals = [], [], [], []
    intrinsics_norm, aspect_ratios, metric_scales = [], [], []
    for image, intrinsics_pix in zip(images, intrinsics):
        img_h, img_w = image.shape[-2:]
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16,
            enabled=use_fp16,
        ):
            coarse = model.forward_coarse(image[None], num_tokens)
        raw_coord = coarse['raw_coord'].float()
        raw_coords.append(raw_coord)
        features.append(coarse['features'][0])
        normals.append(coarse.get('raw_normal', None))
        metric_scales.append(coarse.get('metric_scale', None))
        if 'raw_mask' in coarse:
            mask = coarse['raw_mask'].float().squeeze(1).sigmoid() > 0.5
        else:
            mask = torch.ones(
                raw_coord.shape[:3], dtype=torch.bool, device=device)
        raw_masks.append(mask & torch.isfinite(raw_coord[..., 2]))
        intrinsics_norm.append(torch.as_tensor(
            normalize_intrinsics(intrinsics_pix, img_w, img_h),
            dtype=torch.float32, device=device))
        aspect_ratios.append(img_w / img_h)

    c2ws_t = [torch.as_tensor(c, dtype=torch.float32, device=device)
              for c in c2ws]
    log_scales, shifts = init_gauges(
        model, raw_coords, raw_masks, intrinsics_norm, aspect_ratios,
        metric_scales)

    # Work per view on (H', W') maps at the token grid resolution.
    current_coords = [c[0] for c in raw_coords]     # (H', W', 3)
    masks = [m[0] for m in raw_masks]               # (H', W')

    depths = [metric_depth(c[..., 2], s, t)
              for c, s, t in zip(current_coords, log_scales, shifts)]
    _, valid_count = consistency_energy(
        depths, masks, intrinsics_norm, c2ws_t, return_count=True)
    if valid_count.item() == 0:
        warnings.warn(
            "No overlapping valid pixels between any view pair; "
            "falling back to per-view refinement without consistency.")
        consistency_steps = 0

    if consistency_steps > 0:
        _, log_scales, shifts = optimize_consistency(
            [c[..., 2] for c in current_coords], masks, intrinsics_norm,
            c2ws_t, log_scales, shifts, steps=50, mu=mu,
            gauges_only=True)

    for _ in range(refine_steps):
        anchors = []
        for view in range(n_views):
            with torch.no_grad():
                refined_logz = model._refine_logz(
                    current_coords[view][None], features[view])
            anchors.append(refined_logz[0].float())
        if consistency_steps > 0:
            anchors, log_scales, shifts = optimize_consistency(
                anchors, masks, intrinsics_norm, c2ws_t, log_scales,
                shifts, steps=consistency_steps, mu=mu)
        current_coords = [
            torch.cat([c[..., :2], a[..., None]], dim=-1)
            for c, a in zip(current_coords, anchors)]

    if polish and consistency_steps > 0:
        polished = polish_depths(
            [c[..., 2] for c in current_coords], masks, intrinsics_norm,
            c2ws_t, log_scales, shifts)
        current_coords = [
            torch.cat([c[..., :2], p[..., None]], dim=-1)
            for c, p in zip(current_coords, polished)]

    out_depth, out_points, out_mask, out_normal = [], [], [], []
    for view in range(n_views):
        img_h, img_w = images[view].shape[-2:]
        resize = lambda x: F.interpolate(
            x[None, None], (img_h, img_w), mode='bilinear',
            align_corners=False, antialias=False)[0, 0]
        logz = resize(current_coords[view][..., 2])
        depth = metric_depth(logz, log_scales[view], shifts[view])
        mask = resize(masks[view].float()) > 0.5
        out_depth.append(depth)
        out_mask.append(mask)
        out_points.append(transform_points(
            unproject_depth(depth, intrinsics_norm[view]),
            c2ws_t[view]))
        if normals[view] is not None:
            normal = F.interpolate(
                normals[view].float(), (img_h, img_w), mode='bilinear',
                align_corners=False, antialias=False)
            out_normal.append(F.normalize(
                normal[0].permute(1, 2, 0), dim=-1))

    result = {
        'depth': out_depth,
        'points_world': out_points,
        'mask': out_mask,
        'intrinsics_norm': intrinsics_norm,
        'log_scales': log_scales,
        'shifts': shifts,
    }
    if out_normal:
        result['normal'] = out_normal
    return result
