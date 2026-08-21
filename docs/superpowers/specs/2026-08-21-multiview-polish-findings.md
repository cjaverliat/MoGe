# Multiview Polish: Findings and Proposals

**Date:** 2026-08-21
**Status:** Current implementation measured; proposals not implemented
**Code:** `moge/utils/multiview.py` (`polish_depths`, `deformation_field`)
**Related:** `2026-08-21-multiview-ssr-design.md` (spec),
`../plans/2026-08-21-multiview-ssr.md` (plan)

## Summary

The polish step is the weakest part of the multiview refinement pipeline.
The interleaved SSR/consistency outer loop does nearly all the work; the
polish adds ~10% more cross-view consistency and cannot do better without
trading away per-view accuracy. The reason is structural: after the outer
loop the residual inconsistency is *high-frequency* (occlusion boundaries,
fine shape), and every parameterization tried so far either cannot touch
it (coarse fields) or fixes it by bending geometry toward cross-view
consensus, which is not the same as truth.

## Metrics used

Measured on the synthetic 4-view test set (`tests/render_testset.py`),
real `Ruicheng/moge-3-vitl` weights, against the exact rendered GT depth.
All numbers on the pixel set common to the baseline and multiview masks
(54.9% coverage; the GT background is unbounded and masked out).

- **consistency**: `consistency_energy` over all ordered view pairs, the
  same robust log-depth reprojection energy the optimizer minimizes.
- **AbsRel (median)**: mean `|d - gt| / gt` after per-view *median-scale*
  alignment. This is the e2e test's metric.
- **AbsRel (affine)**: same after the best per-view *(scale, shift)* fit.
- **interior**: AbsRel (affine) excluding a 7px dilation of GT depth
  discontinuities.
- **median factor spread**: std over views of the median alignment factor
  — how much per-view gauge disagreement remains.

**AbsRel (median) is misleading here and AbsRel (affine) is the honest
number.** The median metric aligns scale but leaves shift free, so it
rewards a method that spends its per-view gauge freedom on fitting itself
and penalizes one that spends it on a shared world gauge. That alone
accounts for most of the apparent multiview "regression":

| | AbsRel (med) | AbsRel (affine) | median factor spread |
|---|---|---|---|
| single-view baseline | 0.0610 | 0.0489 | 1.486 ± 0.169 |
| multiview, no polish | 0.0634 | **0.0479** | 1.394 ± **0.014** |

Views agree on scale 12× better after multiview refinement, and per-view
*shape* is better than the baseline (0.0479 < 0.0489) — while the median
metric reports a 4% regression.

## What was measured

### Free per-pixel polish (original implementation)

Variables: H×W free log-depth per view. Anchor: spatial log-depth
*gradients* matched to the pre-polish map (`grad_preservation`), no value
anchor. Gauges frozen.

| polish | AbsRel (affine) | interior | consistency |
|---|---|---|---|
| off | 0.0479 | 0.0464 | 0.00067 |
| free per-pixel | 0.0511 (+6.9%) | 0.0494 | 0.00037 |

Diagnosis: with only a gradient anchor, a per-view *value* field is free
to slide. Degradation was the same size at interior pixels as overall, so
it was not occlusion-boundary bleed — it was low/mid-frequency shape drift
toward the consensus of four views whose errors are correlated (same
network, same scene bias). Consensus ≠ truth. Tuning `lambda_grad`
(2→16) barely moved it; only reducing the step count helped, i.e. the
only working control was "do less of it".

### Deformation-grid polish (current implementation)

Variables: per-view coarse handle grid, bilinearly interpolated to full
resolution and added to the SSR log-depth, refined coarse to fine, with a
smoothness penalty between neighbouring handles. Structure inside a grid
cell cannot be distorted, so no detail anchor is needed. Follows
Robust-CVD's deformation spline and MEDeA's local scaling coefficients.

Grid resolution is a clean monotone dial:

| final grid | AbsRel (affine) | vs baseline | interior | consistency | vs baseline |
|---|---|---|---|---|---|
| no polish | 0.0479 | 0.978× | 0.0464 | 0.00067 | 0.097× |
| 1×1 (global scale) | 0.0479 | 0.978× | 0.0464 | 0.00067 | 0.097× |
| →5×7 | 0.0482 | 0.985× | 0.0467 | 0.00066 | 0.096× |
| →9×12 | 0.0485 | 0.990× | 0.0470 | 0.00065 | 0.093× |
| **→17×24 (default)** | **0.0486** | **0.994×** | **0.0471** | **0.00060** | **0.087×** |
| →33×44 | 0.0509 | 1.039× | 0.0491 | 0.00051 | 0.073× |
| →65×88 | 0.0548 | 1.121× | 0.0527 | 0.00034 | 0.049× |
| *free per-pixel (old)* | *0.0511* | *1.045×* | *0.0494* | *0.00037* | *0.053×* |

The default stops at the last level where accuracy still beats
single-view inference. Note that a 1×1 grid changes nothing: the outer
loop already optimizes a per-view scale, so the polish only starts doing
anything once the field is spatially varying.

**Conclusion:** the coarse-field family is exhausted. Everything below
17×24 is nearly free but nearly useless; everything above buys
consistency at a straight accuracy cost, landing on roughly the same
frontier as the free per-pixel version it replaced.

## Why the coarse field hits a wall

After the outer loop, per-view gauges agree (median factor spread 0.014)
and low-frequency shape agrees. What is left is:

1. **Occlusion boundaries.** Bilinear sampling of the neighbour's depth
   straddles a discontinuity, producing residuals no smooth field can
   remove. The GT itself has a consistency floor of 3.3e-4 on this test
   set for exactly this reason — within a factor of two of what the
   pipeline achieves (6.0e-4), so a large part of the remaining energy
   may not be error at all.
2. **Fine shape disagreement.** Two views recover slightly different
   micro-geometry. Fixing it requires moving individual pixels, which is
   precisely the freedom that caused the drift.

Any method that only reduces *disagreement* will keep walking toward the
shared bias. Progress needs terms that are informative about which view
is *right*, not merely about where they differ.

## Proposals

Ordered by expected value. None implemented.

### 1. MoRe-style point-map graph optimization (recommended)

[MoRe](https://arxiv.org/html/2510.07119) is training-free refinement
built on MoGe specifically, and it is the closest published match to this
pipeline's goal. Key differences from our polish:

- **Parameterize the point map, not the depth map** — points move in
  xyz, not only along their viewing ray, with a *ray-reprojection anchor*
  keeping them near the original ray rather than a value anchor.
- **Planar consistency**: neighbouring points share local tangent planes,
  within and across views.
- **Normal alignment**: predicted normals stay consistent — we already
  have MoGe's normal head wired through `refine_multiview`
  (`raw_normal`), currently only resized and returned, never used as a
  constraint.
- **Regularity priors** back to the original point map and normals.

Why it should beat the deformation grid: the planar and normal terms are
*geometric* evidence, independent of cross-view agreement, so they
constrain fine shape without needing the views to agree first. That
attacks exactly the high-frequency residual the coarse field cannot.

Cost: a new energy with 4-5 loss weights to tune, per-pixel variables in
3D, and neighbourhood structure. Bigger than a bounded change — needs its
own spec and its own plan. Start by validating one term at a time against
the sweep harness below.

### 2. Geometry-aware cross-view filtering (cheap, no optimizer)

Robust-CVD's second stage: after the deformation spline handles
low-frequency alignment, high-frequency detail is fixed by a *filter*,
not the optimizer. For each view, warp the neighbours' depths in,
aggregate with edge-aware weights that refuse to blend across depth
discontinuities, and blend only where views already agree.

Attractive because it directly targets failure mode 1 (occlusion
boundaries) and cannot drift globally — it has no free variables. Risk:
it still averages toward neighbours, so it needs an agreement gate
(reject a neighbour's sample when the residual exceeds the Huber
transition) to avoid re-importing the consensus bias. Small: ~50 lines
reusing `cross_view_residual`'s warp.

### 3. Occlusion-aware sampling instead of a better optimizer

Cheapest of all, and worth doing before either of the above: much of the
remaining energy may be sampling artifacts rather than geometry error.
Options: sample the neighbour's depth with a min-filter or a
discontinuity-aware kernel instead of plain bilinear; drop residuals
whose sampling stencil straddles a depth edge (a mask derivable from the
neighbour's own depth map). Measure the GT consistency floor (3.3e-4)
before and after — if the floor drops, the pipeline's headroom was
sampling noise, and the polish question partly dissolves.

### 4. Confidence-weighted consensus

Weight each view's contribution to the energy by a per-pixel confidence
(MoGe mask logits, view obliquity `n·view_dir`, distance to depth edges)
so that grazing and near-boundary observations do not pull well-observed
ones. Does not fix the consensus-≠-truth problem, but reduces how much
the worst observations dominate. Small change: a weight argument threaded
into `cross_view_residual`.

### Rejected

- **More free-pixel optimization with a stronger anchor.** Measured:
  `lambda_grad` 2→16 was nearly inert; the parameterization is the
  problem, not the weight.
- **Finer grids.** Measured: strictly on the accuracy/consistency
  frontier, no free lunch past 17×24.

## Reproducing the numbers

The measurement scripts were session scratch files, not committed. To
rebuild: render the test set, then for each configuration compare against
the stock per-view path.

```python
# baseline: per-view stock inference with the calibrated focal pinned
fov_x = np.rad2deg(2 * np.arctan(width / (2 * K[0, 0])))
out = model.infer(image, fov_x=fov_x, refine_steps=3)

# multiview
out = multiview.refine_multiview(model, images, ks, c2ws,
                                 refine_steps=5, consistency_steps=15,
                                 polish=True)
```

Metric definitions that matter:

```python
def absrel_affine(pred, gt, mask):
    """AbsRel after the best per-view (scale, shift) fit in depth."""
    p, g = pred[mask], gt[mask]
    scale, shift = np.linalg.lstsq(
        np.stack([p, np.ones_like(p)], axis=1), g, rcond=None)[0]
    return float(np.mean(np.abs(scale * p + shift - g) / g))
```

Compare on the pixel set common to both masks, or the numbers are not
comparable. Sweep `grid_schedule` by passing it through to
`polish_depths`.

## References

- Kopf et al., *Robust Consistent Video Depth Estimation*, CVPR 2021 —
  deformation spline (coarse-to-fine scale handles) plus geometry-aware
  depth filtering. <https://robust-cvd.github.io/>
- *MoRe: Monocular Geometry Refinement via Graph Optimization for
  Cross-View Consistency*, 2026 — training-free, built on MoGe.
  <https://arxiv.org/html/2510.07119>
- Xu et al., *FrozenRecon: Pose-free 3D Scene Reconstruction with Frozen
  Depth Models*, ICCV 2023 — dozens of parameters per frame.
  <https://arxiv.org/abs/2308.05733>
- *MEDeA: Multi-view Efficient Depth Adjustment* — test-time local
  scaling coefficients. <https://arxiv.org/pdf/2406.12048v1>
