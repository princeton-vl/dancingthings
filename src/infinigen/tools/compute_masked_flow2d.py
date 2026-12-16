# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Stamatis Alexandropoulos

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def dense_flow2d(flow3d, clip_px=1000.0):
    """Flow3D channels 0-1 with occluded and out-of-frame pixels kept; NaN only where the flow is non-finite or |flow| > clip_px.
    MaskedFlow2D below is the same two channels with occluded pixels set to NaN."""
    a = flow3d[..., :2].astype(np.float32)
    bad = ~np.isfinite(a).all(-1) | (np.hypot(a[..., 0], a[..., 1]) > clip_px)
    a[bad] = np.nan
    return a


def compute_masked_flow2d(frames_dir: Path):
    from infinigen.core.rendering.post_render import colorize_flow  # needs bpy; imported here so dense_flow2d is usable without Blender

    flow3d_dir = frames_dir / "Flow3D"
    if not flow3d_dir.exists():
        raise ValueError(f"Flow3D not found in {frames_dir}")

    for camera_dir in sorted(flow3d_dir.iterdir()):
        mask_camera_dir = frames_dir / "Flow3DMask" / camera_dir.name
        out_dir = frames_dir / "MaskedFlow2D" / camera_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        dense_dir = frames_dir / "DenseFlow2D" / camera_dir.name
        dense_dir.mkdir(parents=True, exist_ok=True)

        for flow_path in sorted(camera_dir.glob("Flow3D_*.npy")):
            suffix = flow_path.name[len("Flow3D"):]
            mask_path = mask_camera_dir / ("Flow3DMask" + suffix)

            flow3d = np.load(flow_path)
            np.save(dense_dir / ("DenseFlow2D" + suffix), dense_flow2d(flow3d))

            flow2d = flow3d[:, :, :2].astype(np.float32)
            # Flow3DMask stored as 0/255; occluded pixels set to NaN
            mask = np.load(mask_path) > 0
            flow2d[~mask] = np.nan

            npy_path = out_dir / ("MaskedFlow2D" + suffix)
            np.save(npy_path, flow2d)

            vis = colorize_flow(np.nan_to_num(flow2d, nan=0.0))
            if vis is not None:
                nan_mask = np.isnan(flow2d).any(axis=-1)
                vis[nan_mask] = 0
                vis_path = npy_path.with_suffix(".png")
                Image.fromarray(vis).save(vis_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames_dir", type=Path)
    args = parser.parse_args()
    assert args.frames_dir.exists()
    compute_masked_flow2d(args.frames_dir)
