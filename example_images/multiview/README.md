# Multiview demo example

Four calibrated views of a rendered room, used by the "Load example scene"
button in `moge.scripts.app_multiview` and as a ready-made input for
`moge.scripts.infer_multiview`:

```
pixi run python -m moge.scripts.infer_multiview \
    -i example_images/multiview \
    --cameras example_images/multiview/cameras.json \
    -o ./output
```

`cameras.json` is the simple OpenCV format: pixel-unit `K` and OpenCV
camera-to-world `c2w` per frame.

## Regenerating

```
pixi run python tests/render_demo_scene.py
```

That downloads the source assets (~3.8 MB, cached in `tests/.assets/`) and
re-renders the views deterministically, alongside the exact `gt_depth_XX.npy`
maps, which are not committed.

## Why this scene and not the test set

`tests/render_testset.py` renders untextured, flat-shaded primitives. That is
fine for its job — asserting that multiview refinement improves cross-view
consistency *relative* to single-view — but it is far outside MoGe's domain,
and the absolute geometry it produces is bad: fitting GT depth to the
prediction needs a scale of ~1.8 and a shift of ~0.7 m, which flattens the
unprojected point cloud into a slab. On this textured room scene the same fit
is ~0.93 and ~0.1 m, i.e. near-metric, so the fused point cloud is legible.

## Source assets

Rendered from [Poly Haven](https://polyhaven.com/) models and textures
(`WoodenTable_01`, `WoodenChair_01`, `potted_plant_02`, `diagonal_parquet`),
all released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
