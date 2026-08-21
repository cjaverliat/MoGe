"""Extracts one calibrated multiview frame set from Human3.6M.

Takes the first frame of the four synchronized camera videos of a
sequence, undistorts them (H3.6M cameras have noticeable radial
distortion; MoGe and the consistency energy both assume a pinhole
model), and writes a cameras.json in the simple OpenCV format read by
``moge.utils.multiview.load_camera_file``.

Extrinsics convention in the annotations is world-to-camera,
``X_cam = R @ X_world + t``. Verified by projecting the annotated 3D
keypoints through the resulting cameras: they land on the subject in all
four views.

Human3.6M is licence-restricted, so the extracted frames must not be
committed; ``example_images/multiview_h36m/`` is gitignored for that
reason.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_cameras(annotation_dir: Path):
    intrinsics = json.loads(
        (annotation_dir / 'cameras_intrinsics.json').read_text())['annotations']
    extrinsics = json.loads(
        (annotation_dir / 'cameras_extrinsics.json').read_text())['annotations']
    by_view = {e['view_id']: e for e in extrinsics}
    return [(i, by_view[i['view_id']]) for i in intrinsics]


def first_frame(video_path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f'could not read a frame from {video_path}')
        return frame
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', type=Path, required=True,
                        help='Human3.6M dataset root, holding S1/, S5/, ...')
    parser.add_argument('--subject', default='S1')
    parser.add_argument('--sequence', default='Directions')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    annotation_dir = (args.root / args.subject / 'annotations_protocol1'
                      / args.sequence)
    video_dir = args.root / args.subject / 'Videos'
    args.out.mkdir(parents=True, exist_ok=True)

    frames = []
    for intrinsic, extrinsic in load_cameras(annotation_dir):
        view_id = intrinsic['view_id']
        video_path = video_dir / f'{args.sequence}.{view_id}.mp4'
        image = first_frame(video_path)
        height, width = image.shape[:2]

        k = np.asarray(intrinsic['K'], dtype=np.float64)
        distortion = np.asarray(
            intrinsic['distortion_coefficients'], dtype=np.float64)
        # alpha=0 crops to the all-valid region, so every pixel of the
        # undistorted image is real and the pinhole K is exact on it.
        new_k, roi = cv2.getOptimalNewCameraMatrix(
            k, distortion, (width, height), 0, (width, height))
        undistorted = cv2.undistort(image, k, distortion, None, new_k)
        x, y, roi_w, roi_h = roi
        undistorted = undistorted[y:y + roi_h, x:x + roi_w]
        new_k = new_k.copy()
        new_k[0, 2] -= x
        new_k[1, 2] -= y

        rotation = np.asarray(extrinsic['R'], dtype=np.float64)
        translation = np.asarray(extrinsic['t'], dtype=np.float64)
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = rotation, translation
        c2w = np.linalg.inv(w2c)

        name = f'view_{view_id}.png'
        cv2.imwrite(str(args.out / name), undistorted)
        frames.append({'file': name, 'K': new_k.tolist(),
                       'c2w': c2w.tolist()})
        print(f'  {name}: {width}x{height} -> {roi_w}x{roi_h}, '
              f'camera centre {np.round(c2w[:3, 3], 2)}')

    (args.out / 'cameras.json').write_text(
        json.dumps({'frames': frames}, indent=1))
    print(f'wrote {len(frames)} views to {args.out}')


if __name__ == '__main__':
    main()
