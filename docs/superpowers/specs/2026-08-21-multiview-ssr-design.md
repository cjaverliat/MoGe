# Training-Free Multiview Refinement for MoGe-3 (Multiview SSR)

**Date:** 2026-08-21
**Status:** Approved design

## Goal

Given N images of the same object/scene with known per-view intrinsics and
extrinsics, produce N mutually-consistent, world-frame depth/point maps by
leveraging all views jointly inside MoGe-3's Self-Guided Sparse 3D Refinement
(SSR) loop — without any retraining. A fused point cloud is a derived output.

Non-goals: meshing/TSDF fusion, uncalibrated pose estimation, retraining or
finetuning the refiner, Gradio integration.

## Background (code + paper facts this design relies on)

- MoGe-3 = MoGe-2 backbone + `Sparse3DUNet` refiner
  (`moge/model/modules/sparse_unet.py:17`), driven from
  `moge/model/v3.py:168-177`.
- The refiner operates on a factorized point map `(u, v, ζ) = (X/Z, Y/Z,
  log Z)` and predicts only per-pixel log-depth residuals `Δζ` along frozen
  rays. Voxel lattice is `(pixel_row, pixel_col, round(ζ·D))` with `D = 256`
  (`refiner_depth_resolution`), exactly one occupied voxel per pixel at level
  0. Weight-shared feed-forward iterations (default 3; paper shows K=5-7
  stable), re-voxelized from the updated map each step, no latent state
  between steps.
- Refinement runs at token-grid resolution `(base_h·16, base_w·16)`, not the
  input resolution; the resize to input size happens after refinement
  (`v3.py:181-192`).
- The refiner input must be fp32 (fp16 collapses z-bins, `v3.py:74-77`).
- Refinement happens in the *affine* (pre-shift, pre-scale) space. The
  per-view free gauge is `(focal, z-shift t, metric scale s)`:
  `Z_cam = s · (Z_raw + t)`. With known intrinsics the focal is pinned via
  the `fov_x` path (`v3.py:297-310`); only `(s, t)` remain per view.
- `recover_focal_shift` (`moge/utils/geometry_torch.py:118`) is a per-image
  CPU scipy solve — replaced here by a batched torch shift solve since focal
  is known.
- Training-free N-view fusion precedent exists in the repo:
  `merge_panorama_depth` (`moge/utils/panorama.py:108`) solves a global
  log-depth system (gradient + Laplacian terms per view, cross-view
  agreement, scipy `lsmr`, coarse-to-fine). The polish step generalizes this
  from spherical to pinhole cross-projection.

## Architecture

Approach: interleaved plug-and-play alternation. SSR acts as the learned
prior; a multiview consistency projection acts as the data term. SSR always
sees its native one-voxel-per-pixel shell, so pretrained weights stay
in-distribution.

```
images + cameras.json
  → per-view: backbone features + coarse raw map (u, v, ζ) at token-grid res
  → gauge init: focal pinned from K; per-view (s, t) solved jointly so
    unprojected points agree in the world frame
  → outer loop, K_outer ≈ 5 iterations:
      1. SSR step per view: model._refine_logz(raw_coord, features) — native
      2. consistency step: M ≈ 10-20 Adam iterations minimizing
         E = Σ_{ordered pairs (a,b)} Huber( log d_b(π_b(p_a)) − log d_{a→b}(p_a) )
             + μ · Σ_views ‖ζ − ζ_SSR‖²
         over per-view metric log-depth maps and per-view (s, t)
      3. map corrected metric depth back to raw space exactly:
         Z_raw' = Z_cam'/s − t, then ζ' = log Z_raw'; re-voxelize
  → polish (optional, --no-polish to skip): global sparse solve over all
    views' log-depths — per-view gradient/Laplacian terms preserve SSR
    detail, cross-view agreement terms enforce consistency; scipy lsmr,
    coarse-to-fine (panorama.py adapted to pinhole)
  → upsample per-view log-depth to input resolution (same path as infer()),
    rebuild points with calibrated intrinsics
  → outputs: per-view depth, world-frame points, mask, normal + fused PLY
```

### Consistency energy details

- Pixels of view `a` are unprojected with the **calibrated** K (not network
  rays), transformed to world by `c2w_a`, projected into view `b`; `b`'s
  log-depth is bilinearly sampled (`grid_sample`) and compared to the
  projected point's depth in `b`'s camera.
- Robustness: Huber weight on the log residual; pairs dropped when
  out-of-frustum, MoGe-masked in either view, or occluded (relative z-buffer
  tolerance `|d_b − d_{a→b}| / d_b > τ_occ`, default τ_occ = 0.05 before
  robust weighting; Huber handles the rest).
- The prior term μ keeps the consistency step damped so SSR and data term
  alternate stably. Fixed scalar, default μ = 1.0; exposed as a CLI/API
  parameter and tuned once on the synthetic validation set.
- Per-view `(s, t)` are optimized jointly in the same Adam problem; this
  continually re-anchors each view's gauge to the world frame.
- All warping happens at each view's own token-grid resolution. Views may
  have different sizes/intrinsics; nothing assumes a shared grid.

### Gauge initialization

Focal fixed from K per view. Initial `t` from a batched torch version of the
fixed-focal shift solve; initial `s` from `metric_scale` head if present,
then a joint robust refinement (`moge/utils/alignment.py` primitives, e.g.
`align_points_scale_z_shift` style objective, but across views: minimize
cross-view point disagreement in world frame over {(s_i, t_i)}, with view 0's
scale defining the global gauge if the scale head is absent).

## Components

| Unit | Location | Responsibility |
|---|---|---|
| Camera I/O | `moge/utils/multiview.py` | Load simple OpenCV-convention JSON (`{"frames":[{"file","K","c2w"}]}`); optional NeRF `transforms.json` loader with OpenGL→OpenCV conversion. Pure functions. |
| Warp/consistency | `moge/utils/multiview.py` | Cross-view projection, depth sampling, occlusion mask, consistency energy. Pure torch, differentiable, unit-testable without the network. |
| Gauge solve | `moge/utils/multiview.py` | Batched fixed-focal shift solve + joint (s, t) world-frame alignment. |
| Polish solve | `moge/utils/multiview.py` | Pinhole generalization of the panorama global log-depth system. |
| Coarse forward | `moge/model/v3.py` | New small method `forward_coarse(image, num_tokens)` → `(features, raw_coord, mask, normal, metric_scale)`; refactors the first half of `forward` without behavior change. `_refine_logz` reused as-is. |
| Driver | `moge/utils/multiview.py` (`refine_multiview(model, images, intrinsics, extrinsics, ...)`) | Orchestrates the outer loop; owns GPU state. |
| CLI | `moge/scripts/infer_multiview.py`, registered in `moge/scripts/cli.py` | `moge infer_multiview -i imgs/ --cameras cameras.json -o out/ [--refine_steps 5] [--no-polish] [--consistency_steps 15]`. |

## Error handling

- Pair with no overlap → its energy terms vanish naturally. All pairs empty →
  log a warning, output equals stock per-view inference.
- MoGe mask / non-finite pixels excluded from energy, gauge solve, polish,
  and fused output.
- Refiner and consistency math in fp32; backbone may run fp16.
- Mismatched image list vs. cameras JSON, non-invertible extrinsics, wrong K
  shape → raise `ValueError` with the offending frame named.

## Testing / validation

1. **Unit tests (no network), `tests/test_multiview.py`:** analytic scene
   (sphere + plane, exact GT depth, exact cameras) →
   - warp round-trip exactness between views;
   - gauge solve recovers known (s, t) from perturbed inputs;
   - consistency energy ≈ 0 at GT, > 0 under perturbation, gradients descend;
   - occlusion mask correct on constructed occluder.
2. **End-to-end, `tests/render_testset.py` + `tests/test_e2e_multiview.py`:**
   render a textured mesh from 4 viewpoints (pyrender, fallback trimesh
   raycast) with exact K/poses/GT depth. Metrics vs. stock per-view MoGe-3:
   - per-view AbsRel after per-view alignment: multiview ≤ single-view;
   - cross-view consistency error (mean |log d_b − log d_{a→b}| over valid
     pairs): must drop;
   - visual check: fused cloud without view-to-view shell doubling.

## Decisions log

- Per-view refined depths are the refinement substrate; the shared point
  cloud is a fusion byproduct (SSR's update rule is per-ray; a world-space
  lattice would be out-of-distribution).
- Approach: interleaved consistency (chosen) + global polish (chosen);
  cross-view voxel injection into the SSR lattice rejected (breaks the
  one-voxel-per-pixel assumption and bottleneck feature indexing).
- Interface: CLI + camera JSON, with importable Python API underneath.
- Validation: synthesized test set with exact GT.
