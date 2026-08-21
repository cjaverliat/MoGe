"""Renders a synthetic calibrated multiview test set with exact GT depth.

Uses open3d raycasting: a box, a sphere and a cylinder on a ground plane,
lambertian-shaded from the exact surface normals. Writes ``view_XX.png``,
``gt_depth_XX.npy`` and a ``cameras.json`` in the simple OpenCV format
read by ``moge.utils.multiview.load_camera_file``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests import helpers

CENTER = np.array([0.0, 0.0, 0.0])
LIGHT_KEY = np.array([0.5, -0.8, -0.6])
LIGHT_FILL = np.array([-0.7, -0.3, -0.5])


def _checker_colors(vertices: np.ndarray, base, cells: float = 4.0):
    """Per-vertex checkerboard tint of a base color."""
    checker = np.floor(vertices * cells).sum(axis=1) % 2
    return np.asarray(base) * (0.55 + 0.45 * checker[:, None])


def _build_scene():
    import open3d as o3d

    ground = o3d.geometry.TriangleMesh.create_box(4.0, 0.1, 4.0)
    ground.translate((-2.0, 0.5, -2.0))
    box = o3d.geometry.TriangleMesh.create_box(0.7, 0.7, 0.7)
    box.translate((-0.9, -0.2, -0.3))
    sphere = o3d.geometry.TriangleMesh.create_sphere(0.45, resolution=40)
    sphere.translate((0.1, 0.05, 0.2))
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(
        0.25, 0.9, resolution=40)
    cylinder.rotate(cylinder.get_rotation_matrix_from_xyz((np.pi / 2, 0, 0)),
                    center=(0, 0, 0))
    cylinder.translate((0.9, 0.05, -0.4))

    palette = [(0.55, 0.55, 0.58), (0.85, 0.35, 0.30),
               (0.30, 0.55, 0.85), (0.90, 0.75, 0.25)]
    scene = o3d.t.geometry.RaycastingScene()
    colors = []
    for mesh, base in zip((ground, box, sphere, cylinder), palette):
        mesh.compute_vertex_normals()
        vertices = np.asarray(mesh.vertices)
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            _checker_colors(vertices, base))
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        colors.append(np.asarray(mesh.vertex_colors)[
            np.asarray(mesh.triangles)])  # (F, 3, 3) per-corner colors
    return scene, np.concatenate(colors, axis=0)


def _shade(normals: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Two-light lambertian shading with ambient term and gamma."""
    key = LIGHT_KEY / np.linalg.norm(LIGHT_KEY)
    fill = LIGHT_FILL / np.linalg.norm(LIGHT_FILL)
    lit = (0.7 * np.clip(-(normals @ key), 0, None)
           + 0.3 * np.clip(-(normals @ fill), 0, None) + 0.15)
    return np.clip(colors * lit[..., None], 0, 1) ** (1 / 2.2)


def render_testset(
    out_dir: Path,
    n_views: int = 4,
    width: int = 640,
    height: int = 480,
) -> None:
    """Renders the test set into ``out_dir``.

    Args:
        out_dir: destination directory (created if missing).
        n_views: number of camera poses on a 30 degree arc.
        width: image width in pixels.
        height: image height in pixels.
    """
    import cv2
    import open3d as o3d

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene, face_colors = _build_scene()

    focal = 580.0
    intrinsics = np.array([[focal, 0.0, width / 2],
                           [0.0, focal, height / 2],
                           [0.0, 0.0, 1.0]])
    frames = []
    for view in range(n_views):
        angle = np.deg2rad(-15.0 + 30.0 * view / max(n_views - 1, 1))
        eye = CENTER + np.array(
            [3.2 * np.sin(angle), -0.9, -3.2 * np.cos(angle)])
        c2w = helpers.look_at_c2w(eye, CENTER)

        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            intrinsic_matrix=o3d.core.Tensor(intrinsics),
            extrinsic_matrix=o3d.core.Tensor(np.linalg.inv(c2w)),
            width_px=width, height_px=height)
        hits = scene.cast_rays(rays)

        t_hit = hits["t_hit"].numpy()
        directions = rays.numpy()[..., 3:]
        directions = directions / np.linalg.norm(
            directions, axis=-1, keepdims=True)
        # t_hit is along-ray distance; project onto the camera z axis.
        depth = t_hit * (directions @ c2w[:3, 2])
        depth = np.where(np.isfinite(t_hit), depth, np.inf)

        valid = np.isfinite(t_hit)
        normals = hits["primitive_normals"].numpy()
        face_ids = np.where(valid, hits["primitive_ids"].numpy(), 0)
        bary = hits["primitive_uvs"].numpy()
        weights = np.stack(
            [1.0 - bary[..., 0] - bary[..., 1], bary[..., 0], bary[..., 1]],
            axis=-1)
        colors = (face_colors[face_ids] * weights[..., None]).sum(axis=-2)
        image = _shade(normals, colors)
        # Light-gray background gradient where nothing was hit.
        background = np.linspace(0.75, 0.55, height)[:, None, None] * np.ones(
            (height, width, 3))
        image = np.where(valid[..., None], image, background)

        name = f"view_{view:02d}.png"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(
            (image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        np.save(out_dir / f"gt_depth_{view:02d}.npy",
                depth.astype(np.float32))
        frames.append({"file": name, "K": intrinsics.tolist(),
                       "c2w": c2w.tolist()})

    (out_dir / "cameras.json").write_text(
        json.dumps({"frames": frames}, indent=1))
