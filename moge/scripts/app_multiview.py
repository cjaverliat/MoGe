import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import sys
from pathlib import Path
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
import atexit
import functools
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import *

import click


TEMP_DIR = Path(tempfile.gettempdir(), 'moge_multiview')
EXAMPLES = (
    ('Load rendered room (4 views)',
     Path(_package_root, 'example_images', 'multiview')),
    ('Load Human3.6M (4 real calibrated views)',
     Path(_package_root, 'example_images', 'multiview_h36m')),
)

USAGE = """\
Upload **two or more calibrated images** of the same static scene plus a
**camera JSON** describing them. MoGe-3 predicts each view independently, then a
training-free outer loop alternates its sparse refiner with a cross-view
consistency projection so the views agree in a single world frame.

The camera JSON is either the simple OpenCV format

```json
{"frames": [{"file": "view_00.png", "K": [[f,0,cx],[0,f,cy],[0,0,1]], "c2w": [[...4x4...]]}]}
```

or a NeRF-style `transforms.json` (OpenGL poses, converted automatically).
`K` is in pixels of the *original* image and `c2w` is OpenCV camera-to-world.
Image file names in the JSON must match the uploaded files.
"""


@click.command(help='Web demo for multiview-consistent MoGe-3 inference.')
@click.option('--share', is_flag=True, help='Whether to run the app in shared mode.')
@click.option('--pretrained', 'pretrained_model_name_or_path', default='Ruicheng/moge-3-vitl', show_default=True, help='Pretrained model name or path. Must be a v3 checkpoint.')
@click.option('--fp16/--fp32', 'use_fp16', default=True, help='Whether to use fp16 or fp32 for the backbone.')
def main(share: bool, pretrained_model_name_or_path: str, use_fp16: bool):
    print("Import modules...")
    # Lazy import
    import cv2
    import numpy as np
    import torch
    import trimesh
    import gradio as gr
    from starlette.middleware import Middleware
    from starlette.middleware.gzip import GZipMiddleware
    try:
        import spaces   # This is for deployment at huggingface.co/spaces
        HUGGINGFACE_SPACES_INSTALLED = True
    except ImportError:
        HUGGINGFACE_SPACES_INSTALLED = False

    import flex_gemm
    flex_gemm.config.AUTOTUNE_MODE = 'never'    # Disable flex_gemm auto-tuning to avoid latency for the first inference on GPU.

    try:
        import utils3d_moge as utils3d
    except ImportError:
        import utils3d
    from moge.model import import_model_class_by_version
    from moge.utils import multiview
    from moge.utils.vis import colorize_disparity

    print("Load model...")
    model = import_model_class_by_version('v3').from_pretrained(pretrained_model_name_or_path).cuda().eval()
    thread_pool_executor = ThreadPoolExecutor(max_workers=1)
    TEMP_DIR.mkdir(exist_ok=True)

    def delete_later(path: Union[str, os.PathLike], delay: int = 600):
        def _delete():
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
        def _wait_and_delete():
            time.sleep(delay)
            _delete()
        thread_pool_executor.submit(_wait_and_delete)
        atexit.register(_delete)

    def load_scene(image_paths: List[str], cameras_path: str, max_size: int):
        """Matches uploads against the camera file and resizes both together.

        Returns:
            Tuple of (names, RGB uint8 images, pixel intrinsics, c2ws).
        """
        if not image_paths:
            raise gr.Error("Upload at least one image.")
        if cameras_path is None:
            raise gr.Error("Upload a camera JSON file.")
        try:
            frames = multiview.load_camera_file(cameras_path)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            raise gr.Error(f"Invalid camera file: {e}")
        if not frames:
            raise gr.Error("The camera file contains no frames.")

        uploaded = {Path(p).name: p for p in image_paths}
        names, images, intrinsics, c2ws = [], [], [], []
        for frame in frames:
            name = Path(frame.file).name
            if name not in uploaded:
                raise gr.Error(
                    f"'{frame.file}' is listed in the camera file but was not uploaded. "
                    f"Uploaded: {sorted(uploaded)}"
                )
            image = cv2.cvtColor(cv2.imread(uploaded[name]), cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            larger_size = max(height, width)
            K = frame.intrinsics.astype(np.float64)
            if larger_size > max_size:
                image = cv2.resize(image, (0, 0), fx=max_size / larger_size, fy=max_size / larger_size, interpolation=cv2.INTER_AREA)
                # Intrinsics are in pixels, so they must follow the resize.
                K = np.diag([image.shape[1] / width, image.shape[0] / height, 1.0]) @ K
            names.append(name)
            images.append(image)
            intrinsics.append(K)
            c2ws.append(frame.c2w)
        return names, images, intrinsics, c2ws

    # Inference on GPU.
    # The default ZeroGPU budget of 60s is not enough for the first request, which
    # also pays for the Triton kernel compilation inside flex_gemm.
    @(spaces.GPU(duration=180) if HUGGINGFACE_SPACES_INSTALLED else lambda x: x)
    def run_with_gpu(
        images: List[np.ndarray],
        intrinsics: List[np.ndarray],
        c2ws: List[np.ndarray],
        resolution_level: int,
        refine_steps: int,
        consistency_steps: int,
        mu: float,
        polish: bool,
    ) -> Dict[str, List[np.ndarray]]:
        device = torch.device('cuda')
        image_tensors = [torch.tensor(image / 255, dtype=torch.float32, device=device).permute(2, 0, 1) for image in images]
        min_tokens, max_tokens = model.num_tokens_range
        num_tokens = int(min_tokens + (resolution_level / 9) * (max_tokens - min_tokens))
        output = multiview.refine_multiview(
            model, image_tensors, intrinsics, c2ws,
            num_tokens=num_tokens,
            refine_steps=refine_steps,
            consistency_steps=consistency_steps,
            mu=mu,
            polish=polish,
            use_fp16=use_fp16,
        )
        return {
            key: [v.cpu().numpy() for v in value]
            for key, value in output.items() if key in ('depth', 'mask', 'points_world')
        }

    def build_preview(
        points_world: List[np.ndarray],
        depths: List[np.ndarray],
        images: List[np.ndarray],
        masks: List[np.ndarray],
        preview_size: int,
    ) -> trimesh.Trimesh:
        """Merges the per-view point maps into one decimated world-space mesh."""
        meshes = []
        for points, depth, image, mask in zip(points_world, depths, images, masks):
            height, width = mask.shape
            scale = min(preview_size / max(height, width), 1.0)
            if scale < 1.0:
                points = cv2.resize(points, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                depth = cv2.resize(depth, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                image = cv2.resize(image, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask.astype(np.uint8), (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) > 0
            # Drop occlusion edges so the views do not get stitched across depth discontinuities.
            mask = mask & ~utils3d.np.depth_map_edge(depth, ltol=0.02) & np.isfinite(points).all(axis=-1)
            if not mask.any():
                continue
            faces, vertices, vertex_colors, _ = utils3d.np.build_mesh_from_map(
                points, image.astype(np.float32) / 255, utils3d.np.uv_map(mask.shape), mask=mask, tri=True
            )
            meshes.append(trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False))
        if not meshes:
            raise gr.Error("The model produced no valid geometry for these views.")
        merged = trimesh.util.concatenate(meshes)
        # World is OpenCV (y down, z forward); flip to the viewer's y-up frame.
        merged.vertices = merged.vertices * np.array([1, -1, -1], dtype=np.float32)
        return merged

    def run(
        image_paths: List[str],
        cameras_path: str,
        max_size: int = 640,
        resolution_level: str = 'High',
        refine_steps: int = 5,
        consistency_steps: int = 15,
        mu: float = 1.0,
        polish: bool = True,
        preview_size: int = 320,
        request: gr.Request = None,
    ):
        names, images, intrinsics, c2ws = load_scene(image_paths, cameras_path, max_size)

        start = time.time()
        output = run_with_gpu(
            images, intrinsics, c2ws,
            {'Low': 0, 'Medium': 5, 'High': 9}.get(resolution_level, 9),
            refine_steps, consistency_steps, mu, polish and len(images) > 1,
        )
        elapsed = time.time() - start

        output_path = Path(TEMP_DIR, request.session_hash)
        shutil.rmtree(output_path, ignore_errors=True)
        output_path.mkdir(exist_ok=True, parents=True)

        # One disparity range for every view, so the galleries show that the
        # refined depths agree in a single world scale.
        valid_disp = np.concatenate([1 / d[m] for d, m in zip(output['depth'], output['mask'])])
        min_disp, max_disp = np.nanquantile(valid_disp, 0.001), np.nanquantile(valid_disp, 0.999)

        fused_points, fused_colors, files = [], [], []
        depth_gallery, mask_gallery = [], []
        for i, name in enumerate(names):
            depth, mask = output['depth'][i], output['mask'][i]
            points = output['points_world'][i]
            fused_points.append(points[mask])
            fused_colors.append(images[i][mask])
            disparity = (1 / depth - min_disp) / (max_disp - min_disp)
            depth_gallery.append((colorize_disparity(disparity, mask, normalize=False), name))
            mask_gallery.append((mask.astype(np.uint8) * 255, name))

            stem = Path(name).stem
            cv2.imwrite(str(output_path / f'{stem}_depth.exr'), depth.astype(np.float32), [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT])
            files.append(f'{stem}_depth.exr')

        fused_points = np.concatenate(fused_points, axis=0)
        fused_colors = np.concatenate(fused_colors, axis=0)
        multiview.save_ply(output_path / 'fused.ply', fused_points, fused_colors)
        files.append('fused.ply')

        build_preview(output['points_world'], output['depth'], images, output['mask'], preview_size).export(output_path / 'fused_preview.glb')
        files.append('fused_preview.glb')

        for f in files:
            delete_later(output_path / f)

        status = (
            f"**{len(names)} views fused in {elapsed:.1f}s** — {len(fused_points) / 1e6:.2f}M points. "
            f"The 3D preview is decimated to {preview_size}px per view; `fused.ply` in the Download tab is full resolution."
        )
        return (
            str(output_path / 'fused_preview.glb'),
            depth_gallery,
            mask_gallery,
            [(output_path / f).as_posix() for f in files],
            status,
        )

    def load_example(example_dir: Path):
        image_paths = sorted(str(p) for p in example_dir.glob('*.png'))
        return image_paths, str(example_dir / 'cameras.json')

    print("Create Gradio app...")
    with gr.Blocks() as demo:
        gr.Markdown(
            "## Multiview-consistent 3D point maps with [MoGe-3](https://qft-333.github.io/moge3page/)\n"
            f"Model: {pretrained_model_name_or_path}"
        )
        with gr.Accordion(label="How to use", open=False):
            gr.Markdown(USAGE)

        with gr.Row():
            with gr.Column():
                input_images = gr.File(label="Input Images", file_count="multiple", file_types=["image"])
                input_cameras = gr.File(label="Camera JSON", file_count="single", file_types=[".json"])
                for label, example_dir in EXAMPLES:
                    if not (example_dir / 'cameras.json').exists():
                        continue
                    gr.Button(label).click(
                        fn=functools.partial(load_example, example_dir),
                        outputs=[input_images, input_cameras])
                with gr.Accordion(label="Settings", open=False):
                    max_size_input = gr.Number(value=640, label="Maximum Image Size", precision=0, minimum=256, maximum=2048)
                    resolution_level = gr.Dropdown(['Low', 'Medium', 'High'], label="Inference Resolution Level", value='High')
                    refine_steps = gr.Slider(0, 10, value=5, step=1, label="Refine Steps (outer SSR/consistency alternations)")
                    consistency_steps = gr.Slider(0, 50, value=15, step=1, label="Consistency Steps (Adam iterations per projection)")
                    mu = gr.Slider(0.0, 5.0, value=1.0, step=0.1, label="Prior Weight μ (anchors the consistency step to the SSR output)")
                    polish = gr.Checkbox(value=True, label="Gradient-domain polish")
                    preview_size_input = gr.Slider(128, 640, value=320, step=32, label="3D Preview Resolution (per view)")
                submit_btn = gr.Button("Submit", variant="primary")

            with gr.Column():
                status = gr.Markdown("")
                with gr.Tabs():
                    with gr.Tab("3D View"):
                        viewer = gr.Model3D(label="Fused Point Map", display_mode="solid", clear_color=[1.0, 1.0, 1.0, 1.0])
                    with gr.Tab("Depth"):
                        depth_gallery = gr.Gallery(label="Colorized Depth Maps", columns=2, object_fit="contain")
                    with gr.Tab("Mask"):
                        mask_gallery = gr.Gallery(label="Masks", columns=2, object_fit="contain")
                    with gr.Tab("Download"):
                        files = gr.File(type='filepath', label="Output Files")

        submit_btn.click(
            fn=lambda: [None, None, None, None, "Running..."],
            outputs=[viewer, depth_gallery, mask_gallery, files, status]
        ).then(
            fn=run,
            inputs=[input_images, input_cameras, max_size_input, resolution_level, refine_steps, consistency_steps, mu, polish, preview_size_input],
            outputs=[viewer, depth_gallery, mask_gallery, files, status]
        )

    demo.launch(
        share=share,
        allowed_paths=[str(TEMP_DIR)],
        app_kwargs={
            "middleware": [
                Middleware(
                    GZipMiddleware,
                    minimum_size=1024,
                    compresslevel=6,
                )
            ]
        },
    )


if __name__ == '__main__':
    main()
