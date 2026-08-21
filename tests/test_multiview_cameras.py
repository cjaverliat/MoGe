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


def test_save_ply_roundtrip(tmp_path):
    pts = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
    colors = np.random.default_rng(1).integers(
        0, 255, size=(100, 3)).astype(np.uint8)
    path = tmp_path / "out.ply"
    multiview.save_ply(path, pts, colors)
    text = path.read_bytes()
    assert b"element vertex 100" in text
    assert b"property float x" in text
    assert b"property uchar red" in text


def test_opengl_to_opencv_roundtrip():
    rng = np.random.default_rng(0)
    c2w = np.eye(4)
    c2w[:3, 3] = rng.normal(size=3)
    out = multiview.opengl_to_opencv_c2w(c2w)
    np.testing.assert_allclose(out[:3, 3], c2w[:3, 3])  # translation kept
    np.testing.assert_allclose(out[:3, 1], -c2w[:3, 1])  # y flipped
    np.testing.assert_allclose(out[:3, 2], -c2w[:3, 2])  # z flipped
