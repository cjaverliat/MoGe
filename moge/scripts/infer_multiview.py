import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from pathlib import Path
import sys
if (_package_root := str(Path(__file__).absolute().parents[2])) not in sys.path:
    sys.path.insert(0, _package_root)
import json

import click


@click.command(help='Multiview-consistent MoGe-3 inference with calibrated cameras (training-free).')
@click.option('--input', '-i', 'input_dir', type=click.Path(exists=True), required=True, help='Folder containing the input images referenced by the camera file.')
@click.option('--cameras', 'cameras_path', type=click.Path(exists=True), required=True, help='Camera JSON: simple OpenCV format {"frames": [{"file", "K", "c2w"}]} or NeRF transforms.json.')
@click.option('--output', '-o', 'output_dir', type=click.Path(), default='./output', help='Output folder path')
@click.option('--version', 'model_version', type=click.Choice(['v3']), default='v3', help='Model version. Only "v3" has the sparse refiner required here.')
@click.option('--pretrained', 'pretrained_model_name_or_path', type=str, default=None, help='Pretrained model name or path. Defaults to the official checkpoint for the selected version.')
@click.option('--device', 'device_name', type=str, default='cuda', help='Device name (e.g. "cuda", "cuda:0", "cpu"). Defaults to "cuda"')
@click.option('--resolution_level', type=int, default=9, help='An integer [0-9] for the resolution level for inference. Defaults to 9.')
@click.option('--num_tokens', type=int, default=None, help='Number of tokens used for inference. `resolution_level` is ignored if provided.')
@click.option('--refine_steps', type=click.IntRange(min=0), default=5, help='Number of outer SSR/consistency alternations. Defaults to 5.')
@click.option('--consistency_steps', type=click.IntRange(min=0), default=15, help='Adam iterations per consistency projection. Defaults to 15.')
@click.option('--mu', type=float, default=1.0, help='Weight of the prior anchoring the consistency step to the SSR output. Defaults to 1.0.')
@click.option('--no-polish', 'no_polish', is_flag=True, default=False, help='Skip the final gradient-domain polish.')
@click.option('--fp16', 'use_fp16', is_flag=True, help='Use fp16 precision for the backbone.')
def main(
    input_dir: str,
    cameras_path: str,
    output_dir: str,
    model_version: str,
    pretrained_model_name_or_path: str,
    device_name: str,
    resolution_level: int,
    num_tokens: int,
    refine_steps: int,
    consistency_steps: int,
    mu: float,
    no_polish: bool,
    use_fp16: bool,
):
    import cv2
    import numpy as np
    import torch

    from moge.model import import_model_class_by_version
    from moge.utils import multiview

    device = torch.device(device_name)

    try:
        frames = multiview.load_camera_file(cameras_path)
    except (ValueError, json.JSONDecodeError) as e:
        raise click.UsageError(f'Invalid camera file {cameras_path}: {e}')
    if len(frames) == 0:
        raise click.UsageError(f'No frames in {cameras_path}')

    images_rgb, images, intrinsics, c2ws = [], [], [], []
    for frame in frames:
        image_path = Path(input_dir, frame.file)
        if not image_path.exists():
            raise click.UsageError(f'Image not found: {image_path}')
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        images_rgb.append(image)
        images.append(torch.tensor(image / 255, dtype=torch.float32, device=device).permute(2, 0, 1))
        intrinsics.append(frame.intrinsics)
        c2ws.append(frame.c2w)

    if pretrained_model_name_or_path is None:
        default_pretrained_models = {
            'v3': 'Ruicheng/moge-3-vitl',
        }
        pretrained_model_name_or_path = default_pretrained_models[model_version]
    model = import_model_class_by_version(model_version).from_pretrained(pretrained_model_name_or_path).to(device).eval()

    if num_tokens is None:
        min_tokens, max_tokens = model.num_tokens_range
        num_tokens = int(min_tokens + (resolution_level / 9) * (max_tokens - min_tokens))

    output = multiview.refine_multiview(
        model, images, intrinsics, c2ws,
        num_tokens=num_tokens,
        refine_steps=refine_steps,
        consistency_steps=consistency_steps,
        mu=mu,
        polish=not no_polish,
        use_fp16=use_fp16,
    )

    output_root = Path(output_dir)
    output_root.mkdir(exist_ok=True, parents=True)

    fused_points, fused_colors = [], []
    for i, frame in enumerate(frames):
        depth = output['depth'][i].cpu().numpy()
        mask = output['mask'][i].cpu().numpy()
        points = output['points_world'][i].cpu().numpy()

        save_path = output_root / Path(frame.file).stem
        save_path.mkdir(exist_ok=True, parents=True)
        cv2.imwrite(str(save_path / 'depth.exr'), depth, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT])
        cv2.imwrite(str(save_path / 'mask.png'), (mask * 255).astype(np.uint8))
        multiview.save_ply(save_path / 'points.ply', points[mask], images_rgb[i][mask])

        fused_points.append(points[mask])
        fused_colors.append(images_rgb[i][mask])

    multiview.save_ply(
        output_root / 'fused.ply',
        np.concatenate(fused_points, axis=0),
        np.concatenate(fused_colors, axis=0),
    )
    with open(output_root / 'cameras_used.json', 'w') as f:
        json.dump({'frames': [
            {'file': frame.file, 'K': frame.intrinsics.tolist(), 'c2w': frame.c2w.tolist()}
            for frame in frames
        ]}, f, indent=1)

    click.echo(f'Wrote {len(frames)} views and fused.ply to {output_root}')


if __name__ == '__main__':
    main()
