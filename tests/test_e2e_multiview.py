"""End-to-end: real MoGe-3 weights on a synthetic calibrated testset.

Requires: GPU + flex_gemm + network (first run downloads
Ruicheng/moge-3-vitl). Run explicitly:
    pixi run python -m pytest tests/test_e2e_multiview.py -v -m e2e
"""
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
