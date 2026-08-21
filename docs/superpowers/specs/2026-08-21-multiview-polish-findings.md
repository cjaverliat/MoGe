# Multiview Polish: Findings and Proposals

**Date:** 2026-08-21 (metrics recomputed 2026-08-21 after a GT depth fix)
**Status:** Current implementation measured; proposals not implemented
**Code:** `moge/utils/multiview.py` (`polish_depths`, `deformation_field`)
**Related:** `2026-08-21-multiview-ssr-design.md` (spec),
`../plans/2026-08-21-multiview-ssr.md` (plan)

> **Correction.** Every GT-derived number in the first version of this
> document was wrong. `tests/render_testset.py` normalized the ray
> directions returned by open3d's `create_rays_pinhole` while keeping
> `t_hit`, which is expressed in those unnormalized units. GT depth was
> therefore correct at the principal point and up to 28% short at the
> corners. Fixed; all AbsRel figures below are recomputed and are roughly
> 40% lower than previously reported. The `consistency` column never
> touches GT and is unchanged. Every conclusion survives **except** the
> GT consistency floor argument — see *Why the coarse field hits a wall*.

## Summary

The polish step is the weakest part of the multiview refinement pipeline.
The interleaved SSR/consistency outer loop does nearly all the work; the
polish adds ~12% more cross-view consistency and cannot do better without
trading away per-view accuracy. Every parameterization tried so far
either cannot touch the residual (coarse fields) or fixes it by bending
geometry toward cross-view consensus, which is not the same as truth.

Two caveats added in the recomputation, both of which change how much
weight this conclusion deserves:

1. The claim that the residual is mostly irreducible occlusion-boundary
   noise was based on a GT consistency floor that turned out to be a
   rendering bug. The real floor is 33× lower, so there is substantial
   real headroom left.
2. The whole sweep runs on a test set that is far outside MoGe's domain,
   where nothing can work — on an in-domain scene the same pipeline is
   3.3× better than naive fusion. Re-measure before acting on any of it.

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
- **Chamfer**: mean nearest-neighbour distance from the fused predicted
  cloud to the GT cloud plus the reverse, in metres. Added in the
  recomputation: the per-view AbsRel metrics all quotient out some part
  of the gauge, and a fused point cloud is judged on absolute
  world-space geometry, where that gauge matters.

**AbsRel (median) is misleading here and AbsRel (affine) is the honest
number.** The median metric aligns scale but leaves shift free, so it
rewards a method that spends its per-view gauge freedom on fitting itself
and penalizes one that spends it on a shared world gauge. That alone
accounts for most of the apparent multiview "regression":

| | AbsRel (med) | AbsRel (affine) | median factor spread |
|---|---|---|---|
| single-view baseline | 0.0383 | 0.0301 | 1.575 ± 0.178 |
| multiview, no polish | 0.0408 | **0.0285** | 1.481 ± **0.022** |

Views agree on scale 8× better after multiview refinement, and per-view
*shape* is better than the baseline (0.0285 < 0.0301) — while the median
metric reports a 7% regression.

## What was measured

### Free per-pixel polish (original implementation)

Variables: H×W free log-depth per view. Anchor: spatial log-depth
*gradients* matched to the pre-polish map (`grad_preservation`), no value
anchor. Gauges frozen.

| polish | AbsRel (affine) | interior | consistency |
|---|---|---|---|
| off | 0.0479 | 0.0464 | 0.00067 |
| free per-pixel | 0.0511 (+6.9%) | 0.0494 | 0.00037 |

**Not recomputed** — this implementation was replaced by the deformation
grid and no longer exists in the tree, so these two rows still carry the
old inflated AbsRel scale and are comparable only to each other. The
`consistency` values are unaffected by the GT bug and remain valid.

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

| final grid | AbsRel (affine) | vs baseline | interior | consistency | vs baseline | Chamfer |
|---|---|---|---|---|---|---|
| no polish | 0.0285 | 0.947× | 0.0250 | 0.00067 | 0.097× | 1.032 |
| 1×1 (global scale) | 0.0284 | 0.943× | 0.0250 | 0.00067 | 0.097× | 1.028 |
| →5×7 | 0.0286 | 0.950× | 0.0252 | 0.00066 | 0.095× | 1.029 |
| →9×12 | 0.0287 | 0.954× | 0.0254 | 0.00065 | 0.094× | 1.022 |
| **→17×24 (default)** | **0.0292** | **0.970×** | **0.0258** | **0.00059** | **0.085×** | **1.032** |
| →33×44 | 0.0314 | 1.043× | 0.0278 | 0.00050 | 0.072× | 1.026 |
| →65×88 | 0.0354 | 1.176× | 0.0311 | 0.00033 | 0.048× | 1.023 |

The default stops at the last level where accuracy still beats
single-view inference (0.0292 < the baseline's 0.0301; 33×44's 0.0314
does not). Note that a 1×1 grid changes nothing: the outer loop already
optimizes a per-view scale, so the polish only starts doing anything
once the field is spatially varying.

The Chamfer column is flat at ~1.03 m across every configuration,
because on this test set MoGe needs a scale of ~1.5 to match GT and no
amount of polishing fixes a gauge error that large. Nothing here is
measuring reconstruction quality — see *The test set is the wrong scene*
below.

**Conclusion:** the coarse-field family is exhausted. Everything below
17×24 is nearly free but nearly useless; everything above buys
consistency at a straight accuracy cost, landing on roughly the same
frontier as the free per-pixel version it replaced.

## Why the coarse field hits a wall

After the outer loop, per-view gauges agree (median factor spread 0.022)
and low-frequency shape agrees. What is left is:

1. **Occlusion boundaries.** Bilinear sampling of the neighbour's depth
   straddles a discontinuity, producing residuals no smooth field can
   remove.

   > **Corrected.** This section previously claimed GT depth has a
   > consistency floor of 3.3e-4 on this test set, "within a factor of
   > two" of the pipeline's 6.0e-4, and concluded that much of the
   > remaining energy might not be error at all. That floor was almost
   > entirely the GT depth bug. Corrected GT self-consistency is
   > **2e-5**, so the pipeline at 6.7e-4 sits **33× above** the floor,
   > not within 2× of it. The remaining energy is overwhelmingly real
   > disagreement, and there is far more headroom than this document
   > originally concluded. Occlusion-boundary sampling is still a real
   > effect, but it is a small part of the gap rather than most of it.
2. **Fine shape disagreement.** Two views recover slightly different
   micro-geometry. Fixing it requires moving individual pixels, which is
   precisely the freedom that caused the drift.

Any method that only reduces *disagreement* will keep walking toward the
shared bias. Progress needs terms that are informative about which view
is *right*, not merely about where they differ.

## The test set is the wrong scene

Every number above is measured on `tests/render_testset.py`: untextured,
flat-shaded primitives on a bare ground plane. That is a fine fixture for
the e2e test, which only asserts that multiview improves cross-view
consistency *relative* to single-view. It is a bad scene for judging
reconstruction, because it is far outside MoGe's domain — even stock
single-view inference needs a scale of ~1.8 and a shift of ~0.6 m to
match GT, and unprojecting depth that wrong flattens the scene into a
slab.

Measured against `tests/render_demo_scene.py` (a textured room: parquet
floor, walls, furniture — see `example_images/multiview/README.md`),
world-space Chamfer against exact GT, in metres:

| scene | single-view fused | multiview | scale | shift |
|---|---|---|---|---|
| `render_testset` primitives | 1.024 | 1.032 | 1.48 ± 0.02 | — |
| `render_demo_scene` room | 0.208 | **0.064** | 1.00 ± 0.01 | −0.02 |

On the primitives the refinement cannot help at all — it makes four bad
views agree with each other. On the in-domain room it is a 3.3× Chamfer
improvement and a 4.4× accuracy improvement, and MoGe comes out
essentially metric (scale 0.998).

**Consequence for this document:** the polish sweep above concluded the
coarse-field family is exhausted, but it concluded that on a scene where
*nothing* can work. Any of the proposals below should be re-measured on
the room scene before being judged. The e2e test should also grow an
absolute-quality assertion — it currently cannot distinguish "multiview
helped" from "multiview made four wrong views agree".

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

Cheapest of all: sample the neighbour's depth with a min-filter or a
discontinuity-aware kernel instead of plain bilinear; drop residuals
whose sampling stencil straddles a depth edge (a mask derivable from the
neighbour's own depth map).

The original motivation — "much of the remaining energy may be sampling
artifacts rather than geometry error, so the polish question partly
dissolves" — is dead. It rested on the bogus 3.3e-4 GT floor. With the
corrected floor at 2e-5 the pipeline has 33× of real headroom and
nothing dissolves.

**Status: implemented, measured, reverted.** It does not work.

*As an objective*, gating looks excellent. Ranking GT, a globally
scale-corrected output, and the pipeline output by energy — a valid
objective must put GT first — on the room scene:

| sampling | pipeline | GT | GT ranks | kept px |
|---|---|---|---|---|
| bilinear (current) | 5.2e-5 | 3.3e-5 | best | 2.83M |
| nearest | 5.2e-5 | 2.8e-5 | best | 2.83M |
| min-filter | 4.5e-5 | 1.1e-5 | best | 2.80M |
| **bilinear + gate 0.02** | 2.0e-5 | **1.7e-7** | best | 2.64M |

GT already ranks best under the plain bilinear sampler, so the objective
was never invalid; gating widens the GT-vs-output separation from 1.6×
to ~120× while keeping 93% of the pixels.

*As an optimization target*, it is strictly worse, on both scenes:

| scene / config | Chamfer | median factor | consistency (ungated) |
|---|---|---|---|
| room, no polish, gate off | **0.058** | 0.994 ± 0.003 | 6e-5 |
| room, no polish, gate 0.02 | 0.160 | 0.972 ± 0.004 | 2e-4 |
| room, polish, gate off | **0.061** | 0.994 ± 0.002 | 5e-5 |
| room, polish, gate 0.02 | 0.156 | 0.974 ± 0.003 | 2e-4 |
| room, polish, gate 0.05 | 0.135 | 0.978 ± 0.004 | 2e-4 |
| primitives, no polish, gate off | **1.029** | 1.479 ± 0.022 | 6.7e-4 |
| primitives, no polish, gate 0.02 | 1.103 | 1.532 ± 0.024 | 7.5e-4 |
| primitives, polish, gate off | **1.032** | 1.479 ± 0.024 | 6.0e-4 |
| primitives, polish, gate 0.02 | 1.117 | 1.538 ± 0.027 | 6.8e-4 |

Chamfer degrades 2.8× on the room, and the *gauge* degrades with it
(median factor 0.994 → 0.972). The gated solution is even worse under
the plain ungated energy (2e-4 vs 6e-5), so this is not a metric
artifact — it really is a worse solution.

Mechanism: depth discontinuities are exactly the high-parallax pixels
that pin the scale. Gating them removes the most informative
constraints, so scale recovery degrades and everything downstream of it
follows. A sharper *ranking* of fixed candidates is not the same thing
as a better *optimization landscape*, and this is a clean example of the
two coming apart.

The `edge_tol` implementation was reverted; `moge/utils/multiview.py` is
unchanged. If revisited, the gate should apply to the residual weighting
only after the gauges are fixed, not during gauge estimation.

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
`polish_depths` (`refine_multiview` does not expose it; wrap
`multiview.polish_depths` with `functools.partial`).

Two traps that produced wrong numbers the first time round, both worth
re-checking in any new harness:

- **open3d ray normalization.** `create_rays_pinhole` returns
  *unnormalized* directions whose camera-space z component is 1, so
  `t_hit` is already the z-depth. Normalizing the directions and
  projecting onto the camera z axis silently shortens depth by `|d|` —
  exact at the principal point, 28% short at the corners of a 640×480
  frame at f=500. Validate any GT renderer against
  `helpers.plane_depth`, which uses `multiview.uv_grid` and so shares
  the pipeline's pixel-centre convention; agreement should be ~1e-7
  relative.
- **AbsRel hides gauge error.** Median-scale alignment quotients out
  exactly the scale error, and affine alignment additionally quotients
  out the shift, that determine whether the unprojected point cloud has
  the right shape. A configuration can improve on both while the fused
  reconstruction gets worse. Always report Chamfer alongside them.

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
