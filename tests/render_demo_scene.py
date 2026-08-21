"""Renders the textured indoor scene shipped as the multiview demo example.

Composes CC0 Poly Haven props into a room corner and raycasts N calibrated
views, writing ``view_XX.png``, ``gt_depth_XX.npy`` and a ``cameras.json``
in the simple OpenCV format read by
``moge.utils.multiview.load_camera_file``.

Unlike ``render_testset.py`` this samples real UV textures and shades from
interpolated vertex normals. That matters: on the untextured flat-shaded
primitives of the test set, MoGe-3 needs a scale of ~1.8 and a shift of
~0.7 m to match GT, which flattens the unprojected point cloud. On this
scene the same fit is ~0.93 and ~0.1 m, i.e. near-metric.

Source assets are CC0 (public domain) from Poly Haven and are downloaded
on first run; only the rendered PNGs are committed.

World convention: OpenCV, y down (so "up" is -y). Poly Haven glTF is
y-up, rotated 180 deg about x on load.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

MODELS = ('WoodenTable_01', 'WoodenChair_01', 'potted_plant_02')
FLOOR_TEXTURE = 'diagonal_parquet'
POLY_HAVEN_API = 'https://api.polyhaven.com/files'

# glTF y-up -> our y-down world (rotation, not a reflection).
Y_UP_TO_Y_DOWN = np.diag([1.0, -1.0, -1.0])

LIGHT_KEY = np.array([0.4, -1.0, -0.35])
LIGHT_FILL = np.array([-0.8, -0.4, -0.5])


class Surface:
    """Triangles carrying per-corner uv and a texture to sample."""

    def __init__(self, vertices, faces, normals, face_uvs, texture):
        self.vertices = vertices
        self.faces = faces
        self.normals = normals          # (V, 3) vertex normals
        self.face_uvs = face_uvs        # (F, 3, 2)
        self.texture = texture          # (h, w, 3) float in [0, 1]


def _download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # The API rejects urllib's default User-Agent.
    request = urllib.request.Request(url, headers={'User-Agent': 'curl/8.0'})
    with urllib.request.urlopen(request) as response:
        path.write_bytes(response.read())
    print(f'  downloaded {path.name}')


def fetch_assets(assets_dir: Path) -> None:
    """Downloads the CC0 source assets, skipping anything already present.

    Only the glTF, its buffer and the diffuse textures are fetched; the
    lambertian shading here has no use for normal or ARM maps.
    """
    def api(slug):
        request = urllib.request.Request(
            f'{POLY_HAVEN_API}/{slug}', headers={'User-Agent': 'curl/8.0'})
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    for slug in MODELS:
        entry = api(slug)['gltf']['1k']['gltf']
        _download(entry['url'], assets_dir / slug / f'{slug}_1k.gltf')
        for relative, info in entry.get('include', {}).items():
            if relative.endswith('.bin') or '_diff_' in relative:
                _download(info['url'], assets_dir / slug / relative)

    entry = api(FLOOR_TEXTURE)['Diffuse']['1k']['jpg']
    _download(entry['url'],
              assets_dir / 'textures' / f'{FLOOR_TEXTURE}_diff_1k.jpg')


def _yaw(degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), 0.0, np.sin(a)],
                     [0.0, 1.0, 0.0],
                     [-np.sin(a), 0.0, np.cos(a)]])


def load_prop(assets_dir: Path, slug: str, scale: float, yaw_deg: float,
              translate) -> list[Surface]:
    """Loads a Poly Haven glTF prop into y-down world space."""
    import trimesh

    path = assets_dir / slug / f'{slug}_1k.gltf'
    loaded = trimesh.load(path, process=False)
    meshes = (loaded.dump(concatenate=False)
              if isinstance(loaded, trimesh.Scene) else [loaded])

    transform = _yaw(yaw_deg) @ Y_UP_TO_Y_DOWN * scale
    surfaces = []
    for mesh in meshes:
        material = getattr(mesh.visual, 'material', None)
        image = getattr(material, 'baseColorTexture', None)
        if image is None or mesh.visual.uv is None:
            continue
        texture = np.asarray(image.convert('RGB'), np.float32) / 255.0
        vertices = np.asarray(mesh.vertices) @ transform.T + translate
        # Normals transform by the same rotation; the uniform scale drops out.
        normals = np.asarray(mesh.vertex_normals) @ transform.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        faces = np.asarray(mesh.faces)
        surfaces.append(Surface(vertices, faces, normals,
                                np.asarray(mesh.visual.uv)[faces], texture))
    if not surfaces:
        raise RuntimeError(f'{slug}: no textured mesh found')
    return surfaces


def make_quad(corners: np.ndarray, tiles: float,
              texture: np.ndarray) -> Surface:
    """A textured quad from 4 corners given in winding order."""
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0.0, 0.0], [tiles, 0.0], [tiles, tiles], [0.0, tiles]])
    edge_a, edge_b = corners[1] - corners[0], corners[3] - corners[0]
    normal = np.cross(edge_a, edge_b)
    normal /= np.linalg.norm(normal)
    return Surface(corners, faces, np.tile(normal, (4, 1)), uv[faces], texture)


def load_texture(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB'), np.float32) / 255.0


def flat_texture(color) -> np.ndarray:
    """A 2x2 constant texture, for untextured surfaces like painted walls."""
    return np.tile(np.asarray(color, np.float32), (2, 2, 1))


def _sample(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest-neighbour texture lookup with wrapping.

    trimesh stores uv with the origin at the bottom-left, so v is flipped
    relative to the image row order.
    """
    height, width = texture.shape[:2]
    x = np.mod((uv[..., 0] * (width - 1)).astype(np.int64), width)
    y = np.mod(((1.0 - uv[..., 1]) * (height - 1)).astype(np.int64), height)
    return texture[y, x]


def _shade(normals: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """Lambertian shading in linear space; albedo arrives sRGB-encoded."""
    key = LIGHT_KEY / np.linalg.norm(LIGHT_KEY)
    fill = LIGHT_FILL / np.linalg.norm(LIGHT_FILL)
    # Two-sided: props have inconsistent winding, so use |n.l|.
    lit = (0.75 * np.abs(normals @ key)
           + 0.35 * np.abs(normals @ fill) + 0.25)
    linear = albedo ** 2.2 * lit[..., None]
    return np.clip(linear, 0, 1) ** (1 / 2.2)


def build_scene(surfaces: list[Surface]):
    """Raycasting scene plus flat per-primitive lookup tables.

    All surfaces go into a single mesh: Open3D's ``primitive_ids`` are
    indices *within* a geometry, so several geometries would need
    ``geometry_ids`` too. One mesh keeps the ids a direct index into the
    concatenated per-face tables.
    """
    import open3d as o3d

    vertices, faces, all_uvs, all_normals, texture_ids, textures = (
        [], [], [], [], [], [])
    offset = 0
    for index, surface in enumerate(surfaces):
        vertices.append(surface.vertices)
        faces.append(surface.faces + offset)
        offset += len(surface.vertices)
        all_uvs.append(surface.face_uvs)
        all_normals.append(surface.normals[surface.faces])
        texture_ids.append(np.full(len(surface.faces), index))
        textures.append(surface.texture)

    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(
        np.concatenate(vertices), o3d.core.float32)
    mesh.triangle.indices = o3d.core.Tensor(
        np.concatenate(faces), o3d.core.uint32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    return (scene, np.concatenate(all_uvs), np.concatenate(all_normals),
            np.concatenate(texture_ids), textures)


def render(out_dir: Path, assets_dir: Path, n_views: int = 4,
           width: int = 640, height: int = 480) -> None:
    """Renders the demo scene into ``out_dir``.

    Args:
        out_dir: destination directory (created if missing).
        assets_dir: cache directory holding the downloaded CC0 assets.
        n_views: number of camera poses on a 56 degree arc.
        width: image width in pixels.
        height: image height in pixels.
    """
    import cv2
    import open3d as o3d
    from tests import helpers

    out_dir.mkdir(parents=True, exist_ok=True)
    # Room: 6 x 6 m floor at y = 0, walls rising to y = -2.6 (up is -y).
    room, wall_top = 3.0, -2.6
    parquet = load_texture(
        assets_dir / 'textures' / f'{FLOOR_TEXTURE}_diff_1k.jpg')
    wall = flat_texture([0.82, 0.79, 0.73])
    surfaces = [
        make_quad(np.array([[-room, 0.0, -room], [room, 0.0, -room],
                            [room, 0.0, room], [-room, 0.0, room]]),
                  6.0, parquet),
        # Back wall (+z) and left wall (-x); the cameras look from -z.
        make_quad(np.array([[-room, 0.0, room], [room, 0.0, room],
                            [room, wall_top, room],
                            [-room, wall_top, room]]), 1.0, wall),
        make_quad(np.array([[-room, 0.0, -room], [-room, 0.0, room],
                            [-room, wall_top, room],
                            [-room, wall_top, -room]]), 1.0, wall),
        *load_prop(assets_dir, 'WoodenTable_01', 1.0, 15.0,
                   np.array([0.0, 0.0, 0.4])),
        *load_prop(assets_dir, 'WoodenChair_01', 0.62, -100.0,
                   np.array([-1.2, 0.0, 0.7])),
        *load_prop(assets_dir, 'potted_plant_02', 1.0, 0.0,
                   np.array([1.5, 0.0, 0.9])),
    ]
    scene, face_uvs, face_normals, texture_ids, textures = build_scene(surfaces)

    focal = 500.0
    intrinsics = np.array([[focal, 0.0, width / 2],
                           [0.0, focal, height / 2],
                           [0.0, 0.0, 1.0]])
    target = np.array([0.0, -0.35, 0.0])
    frames = []
    for view in range(n_views):
        angle = np.deg2rad(-28.0 + 56.0 * view / max(n_views - 1, 1))
        eye = target + np.array([3.5 * np.sin(angle), -1.0,
                                 -3.5 * np.cos(angle)])
        c2w = helpers.look_at_c2w(eye, target)

        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            intrinsic_matrix=o3d.core.Tensor(intrinsics),
            extrinsic_matrix=o3d.core.Tensor(np.linalg.inv(c2w)),
            width_px=width, height_px=height)
        hits = scene.cast_rays(rays)

        t_hit = hits['t_hit'].numpy()
        valid = np.isfinite(t_hit)
        # create_rays_pinhole returns *unnormalized* directions whose camera
        # z component is 1, so t_hit is already the z-depth. Normalizing them
        # while keeping t_hit would shrink depth by |d| (28% at the corners).
        depth = np.where(valid, t_hit, np.inf)

        ids = np.where(valid, hits['primitive_ids'].numpy(), 0)
        bary = hits['primitive_uvs'].numpy()
        weights = np.stack(
            [1.0 - bary[..., 0] - bary[..., 1], bary[..., 0], bary[..., 1]],
            axis=-1)[..., None]
        uv = (face_uvs[ids] * weights).sum(axis=-2)
        normals = (face_normals[ids] * weights).sum(axis=-2)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12

        albedo = np.zeros((height, width, 3), np.float32)
        for index, texture in enumerate(textures):
            selected = texture_ids[ids] == index
            if selected.any():
                albedo[selected] = _sample(texture, uv[selected])
        image = _shade(normals, albedo)
        # Soft wall-ish background where nothing was hit.
        background = np.linspace(0.80, 0.62, height)[:, None, None] * np.ones(
            (height, width, 3)) * np.array([1.0, 0.98, 0.95])
        image = np.where(valid[..., None], image, background)

        name = f'view_{view:02d}.png'
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(
            (image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        np.save(out_dir / f'gt_depth_{view:02d}.npy', depth.astype(np.float32))
        frames.append({'file': name, 'K': intrinsics.tolist(),
                       'c2w': c2w.tolist()})
        print(f'  {name}: depth [{depth[valid].min():.2f}, '
              f'{depth[valid].max():.2f}] m, coverage {valid.mean():.2f}')

    (out_dir / 'cameras.json').write_text(
        json.dumps({'frames': frames}, indent=1))
    print(f'wrote {n_views} views to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--out', type=Path,
        default=Path(__file__).parents[1] / 'example_images' / 'multiview',
        help='Destination for the rendered views and cameras.json.')
    parser.add_argument(
        '--assets', type=Path, default=Path(__file__).parent / '.assets',
        help='Cache directory for the downloaded CC0 source assets.')
    parser.add_argument('--n_views', type=int, default=4)
    args = parser.parse_args()

    fetch_assets(args.assets)
    render(args.out, args.assets, n_views=args.n_views)
