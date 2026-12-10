# Copyright (C) 2023, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors:
# - Karhan Kayan: Eevee render task
# - Stamatis Alexandropoulos: DancingThings additions

import logging
import os
import pickle
import random
import shutil
import time
import typing
from collections import defaultdict
from pathlib import Path

# ruff: noqa: E402
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # This must be done BEFORE import cv2.
# See https://github.com/opencv/opencv/issues/21326#issuecomment-1008517425

import bpy
import gin
import numpy as np
from packaging.version import Version

import infinigen.assets.scatters
from infinigen._optimized import optimizable
from infinigen.core import init
from infinigen.core.placement import camera as cam_util
from infinigen.core.rendering.render import render_image
from infinigen.core.rendering.resample import resample_scene
from infinigen.core.tagging import tag_system
from infinigen.core.util import blender as butil
from infinigen.core.util import exporting
from infinigen.core.util.logging import Timer, create_text_file, save_polycounts
from infinigen.core.util.math import int_hash
from infinigen.core.util.organization import Task
from infinigen.terrain import Terrain
from infinigen.tools.export import export_scene, triangulate_meshes
from infinigen_examples.animate_scene import animate
from infinigen_examples.dancing_things import sky as sky_cell
from infinigen_examples.dancing_things import textures

logger = logging.getLogger(__name__)


def get_scene_tag(name):
    try:
        o = next(o for o in bpy.data.objects if o.name.startswith(f"{name}="))
        return o.name.split("=")[-1].strip("'\"")
    except StopIteration:
        return None


@gin.configurable
def render(
    scene_seed,
    output_folder,
    camera,
    render_image_func=render_image,
    resample_idx=None,
    hide_water=False,
):
    if hide_water and "water_fine" in bpy.data.objects:
        logger.info("Hiding water fine")
        bpy.data.objects["water_fine"].hide_render = True
        bpy.data.objects["water_fine"].hide_viewport = True
    if resample_idx is not None and resample_idx != 0:
        resample_scene(int_hash((scene_seed, resample_idx)))
    with Timer("Render Frames"):
        render_image_func(frames_folder=Path(output_folder), camera=camera)


def resolve_shutter_table(shutter_table, output_folder):
    if shutter_table != "auto":
        return shutter_table
    path = Path(output_folder).resolve().parent.parent / "shutter_table.json"
    if not path.exists():
        raise FileNotFoundError(
            f"shutter table {path} not found: run through manage_jobs.py --shutter_table, build it with "
            "infinigen_examples/dancing_things/make_shutter_table.py, or pass render_eevee.shutter_table"
        )
    return path


def scene_shutter(table_path):
    """(sharp, shutter) of this scene from a make_shutter_table.py JSON, keyed by the raw --seed string."""
    import json

    table = json.load(open(table_path))["table"]
    seed = init.SCENE_SEED_STR
    if seed not in table:
        raise KeyError(f"seed {seed} not in shutter table {table_path}")
    e = table[seed]
    return bool(e["sharp"]), float(e["shutter"])


@gin.configurable
def render_eevee(
    scene_seed,
    output_folder,
    camera,
    render_type="full",
    resample_idx=None,
    hide_water=False,
    frame_range=[1, 1],
    dancing_things=False,
    shutter_table=None,
):
    """Render using the new Eevee API from infinigen2.
    """
    import procfunc as pf

    from infinigen2.exporters import render_eevee as eevee_module
    from infinigen2.exporters.util.blender_render import DisplacementMode
    from infinigen2.exporters.util.format import ExportType, RenderPass

    if hide_water and "water_fine" in bpy.data.objects:
        logger.info("Hiding water fine")
        bpy.data.objects["water_fine"].hide_render = True
        bpy.data.objects["water_fine"].hide_viewport = True
    if resample_idx is not None and resample_idx != 0:
        resample_scene(int_hash((scene_seed, resample_idx)))

    # Wrap the Blender camera as a procfunc CameraObject
    pf_camera = pf.CameraObject(camera)

    # Get all mesh objects in the scene - wrap them as procfunc objects.
    # Objects with children are skipped on both paths: procfunc's MeshObject refuses them, and indoor
    # ceiling lamps carry a point light as a child, so the stock list would fail on such scenes.
    objects = [
        pf.MeshObject(obj)
        for obj in bpy.data.objects
        if obj.type == "MESH" and not obj.children
    ]

    frame_start = frame_range[0]
    frame_end = frame_range[1]

    with Timer("Render Eevee Frames"):
        if dancing_things:
            from infinigen.tools.datarelease_toolkit import reorganize_old_framesfolder
            from infinigen.tools.suffixes import get_suffix

            camrig_id, subcam_id = cam_util.get_id(camera)
            suffix = get_suffix(
                dict(cam_rig=camrig_id, resample=0, frame="%f", subcam=subcam_id)
            )
            render_kwargs = dict(
                use_raytracing=True,
                displacement_mode=DisplacementMode.BUMP,
                isolate=False,
            )
            gt_kwargs = dict(displacement_mode=DisplacementMode.BUMP, isolate=False)
        else:
            suffix = "_%f"
            render_kwargs = {}
            gt_kwargs = {}
        if render_type == "full":
            # Main rendering passes
            render_passes = [
                RenderPass(ExportType.IMAGE, Path("Image" + suffix + ".png"), np.uint8),
            ]
            motion_blur_shutter = None
            if dancing_things and shutter_table is not None:
                sharp, shutter = scene_shutter(
                    resolve_shutter_table(shutter_table, output_folder)
                )
                bpy.context.scene.render.use_motion_blur = not sharp
                motion_blur_shutter = None if sharp else shutter
                logger.warning(
                    "SHUTTER seed=%s sharp=%s shutter=%s use_motion_blur=%s",
                    init.SCENE_SEED_STR,
                    sharp,
                    "off" if sharp else f"{shutter:.3f}",
                    bpy.context.scene.render.use_motion_blur,
                )
            eevee_module.render_eevee(
                objects=objects,
                camera=pf_camera,
                output_folder=Path(output_folder),
                render_passes=render_passes,
                frame_start=frame_start,
                frame_end=frame_end,
                resolution=(
                    bpy.context.scene.render.resolution_x,
                    bpy.context.scene.render.resolution_y,
                ),
                motion_blur_shutter=motion_blur_shutter,
                **render_kwargs,
            )
        elif render_type == "flat" or (
            dancing_things and render_type == "optical_flow"
        ):
            # Ground truth rendering passes
            if dancing_things:
                gt_render_passes = []
                if render_type == "flat":
                    gt_render_passes += [
                        RenderPass(
                            ExportType.DEPTH,
                            Path("Depth" + suffix + ".npy"),
                            np.float32,
                        ),
                        RenderPass(
                            ExportType.SURFACE_NORMAL,
                            Path("SurfaceNormal" + suffix + ".npy"),
                            np.float32,
                        ),
                        RenderPass(
                            ExportType.OBJECT_INDEX,
                            Path("ObjectIndex" + suffix + ".npy"),
                            np.uint32,
                        ),
                    ]
                gt_render_passes.append(
                    RenderPass(
                        ExportType.OPTICAL_FLOW,
                        Path("OpticalFlow" + suffix + ".npy"),
                        np.float32,
                    )
                )
            else:
                gt_render_passes = [
                    RenderPass(ExportType.DEPTH, Path("Depth_%f.npy"), np.float32),
                    RenderPass(
                        ExportType.SURFACE_NORMAL,
                        Path("SurfaceNormal_%f.npy"),
                        np.float32,
                    ),
                    RenderPass(
                        ExportType.OPTICAL_FLOW, Path("OpticalFlow_%f.npy"), np.float32
                    ),
                    RenderPass(
                        ExportType.OBJECT_INDEX, Path("ObjectIndex_%f.npy"), np.uint32
                    ),
                ]
            eevee_module.render_eevee_ground_truth(
                objects=objects,
                camera=pf_camera,
                output_folder=Path(output_folder),
                render_passes=gt_render_passes,
                frame_start=frame_start,
                frame_end=frame_end,
                resolution=(
                    bpy.context.scene.render.resolution_x,
                    bpy.context.scene.render.resolution_y,
                ),
                **gt_kwargs,
            )
        else:
            raise ValueError(f"Unknown render_type: {render_type}")
    if dancing_things:
        reorganize_old_framesfolder(Path(output_folder))


def is_static(obj):
    while True:
        if obj.name.startswith("scatter:"):
            return False
        if obj.users_collection[0].name.startswith("assets:"):
            return False
        if obj.constraints is not None and len(obj.constraints) > 0:
            return False
        if obj.animation_data is not None:
            return False
        if (
            obj.data is not None
            and hasattr(obj.data, "shape_keys")
            and obj.data.shape_keys is not None
            and obj.data.shape_keys.animation_data is not None
        ):
            return False
        for modifier in obj.modifiers:
            if modifier.type == "NODES":
                if modifier.node_group.animation_data is not None:
                    return False
            elif modifier.type == "ARMATURE":
                return False

        if obj.parent is None:
            break
        obj = obj.parent
    return True


@optimizable("RUNTIME", "infinigen.perf.core.execute_tasks")
def _open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))


@optimizable("RUNTIME", "infinigen.perf.core.execute_tasks")
def _save_scene(path):
    bpy.ops.wm.save_mainfile(filepath=str(path))


@gin.configurable
def save_meshes(
    scene_seed: int,
    output_folder: Path,
    cameras: list[bpy.types.Object],
    frame_range,
    resample_idx=False,
    point_trajectory_src_frame=1,
):
    if resample_idx is not None and resample_idx > 0:
        resample_scene(int_hash((scene_seed, resample_idx)))

    triangulate_meshes()

    for col in bpy.data.collections:
        col.hide_viewport = col.hide_render

    previous_frame_mesh_id_mapping = dict()
    current_frame_mesh_id_mapping = defaultdict(dict)

    # save static meshes
    for obj in bpy.data.objects:
        obj.hide_viewport = not (not obj.hide_render and is_static(obj))
    frame_idx = point_trajectory_src_frame
    frame_info_folder = output_folder / f"frame_{frame_idx:04d}"
    frame_info_folder.mkdir(parents=True, exist_ok=True)

    logger.info("Working on static objects")
    exporting.save_obj_and_instances(
        frame_info_folder / "static_mesh",
        previous_frame_mesh_id_mapping,
        current_frame_mesh_id_mapping,
    )
    previous_frame_mesh_id_mapping = dict(current_frame_mesh_id_mapping)
    current_frame_mesh_id_mapping.clear()

    for obj in bpy.data.objects:
        obj.hide_viewport = not (not obj.hide_render and not is_static(obj))

    for frame_idx in set(
        [point_trajectory_src_frame]
        + list(range(int(frame_range[0]), int(frame_range[1] + 2)))
    ):
        bpy.context.scene.frame_set(frame_idx)
        bpy.context.view_layer.update()
        frame_info_folder = output_folder / f"frame_{frame_idx:04d}"
        frame_info_folder.mkdir(parents=True, exist_ok=True)
        logger.info(f"save_meshes processing {frame_idx=}")

        exporting.save_obj_and_instances(
            frame_info_folder / "mesh",
            previous_frame_mesh_id_mapping,
            current_frame_mesh_id_mapping,
        )
        for cam in cameras:
            cam_util.save_camera_parameters(
                camera_obj=cam,
                output_folder=frame_info_folder / "cameras",
                frame=frame_idx,
            )
        previous_frame_mesh_id_mapping = dict(current_frame_mesh_id_mapping)
        current_frame_mesh_id_mapping.clear()


def validate_version(scene_version):
    if (
        scene_version is None
        or Version(scene_version).release[:2]
        != Version(infinigen.__version__).release[:2]
    ):
        raise ValueError(
            f"infinigen_examples/generate_nature.py {infinigen.__version__=} attempted to load a scene created by version {scene_version=}"
        )
    if scene_version != infinigen.__version__:
        logger.warning(
            f"{infinigen.__version__=} has minor version mismatch with {scene_version=}"
        )


@gin.configurable
def group_collections(config):
    for config in config:  # Group collections before fine runs
        butil.group_in_collection(
            [o for o in bpy.data.objects if o.name.startswith(f"{config['name']}:")],
            config["name"],
        )
        butil.group_toplevel_collections(
            config["name"],
            hide_viewport=config["hide_viewport"],
            hide_render=config["hide_render"],
        )


@gin.configurable
def execute_tasks(
    compose_scene_func: typing.Callable,
    populate_scene_func: typing.Callable,
    input_folder: Path,
    output_folder: Path,
    task: str,
    scene_seed: int,
    frame_range: tuple[int],
    camera_id: tuple[int],
    resample_idx: int = None,
    output_blend_name: str = "scene.blend",
    generate_resolution=(1280, 720),
    fps: int = 24,
    reset_assets=True,
    dryrun=False,
    optimize_terrain_diskusage=False,
    point_trajectory_src_frame=1,
    dancing_things=False,
    simpleproc_style_textures=False,
    sky=False,
):
    if input_folder != output_folder:
        if reset_assets:
            if os.path.islink(output_folder / "assets"):
                os.unlink(output_folder / "assets")
            elif (output_folder / "assets").exists():
                shutil.rmtree(output_folder / "assets")
        if (
            (not os.path.islink(output_folder / "assets"))
            and (not (output_folder / "assets").exists())
            and input_folder is not None
            and (input_folder / "assets").exists()
        ):
            os.symlink(input_folder / "assets", output_folder / "assets")
            # in this way, even coarse task can have input_folder to have pregenerated on-the-fly assets (e.g., in last run) to speed up developing

    if dryrun:
        time.sleep(15)
        return

    if Task.Coarse not in task and task != Task.FineTerrain:
        with Timer("Reading input blendfile"):
            _open_scene(input_folder / "scene.blend")
            tag_system.load_tag(path=str(input_folder / "MaskTag.json"))
        butil.approve_all_drivers()

    if frame_range[1] < frame_range[0]:
        raise ValueError(
            f"{frame_range=} is invalid, frame range must be nonempty. Blender end frame is INCLUSIVE"
        )

    logger.info(
        f"Processing frames {frame_range[0]} through {frame_range[1]} inclusive"
    )
    bpy.context.scene.frame_start = int(frame_range[0])
    bpy.context.scene.frame_end = int(frame_range[1])
    bpy.context.scene.frame_set(int(frame_range[0]))
    bpy.context.scene.render.fps = fps
    bpy.context.scene.render.resolution_x = generate_resolution[0]
    bpy.context.scene.render.resolution_y = generate_resolution[1]
    bpy.context.view_layer.update()

    init.configure_blender()

    if Task.Coarse in task:
        butil.clear_scene(targets=[bpy.data.objects])
        butil.spawn_empty(f"{infinigen.__version__=}")
        info = compose_scene_func(output_folder, scene_seed)
        outpath = output_folder / "assets"
        outpath.mkdir(exist_ok=True)
        with open(outpath / "info.pickle", "wb") as f:
            pickle.dump(info, f, protocol=pickle.HIGHEST_PROTOCOL)

    camera_rigs = cam_util.get_camera_rigs()
    camrig_id, subcam_id = camera_id
    active_camera = camera_rigs[camrig_id].children[subcam_id]
    cam_util.set_active_camera(active_camera)

    group_collections()

    if Task.Populate in task and populate_scene_func is not None:
        populate_scene_func(output_folder, scene_seed, camera_rigs)

    need_terrain_processing = "atmosphere" in bpy.data.objects

    if Task.FineTerrain in task and need_terrain_processing:
        with open(output_folder / "assets" / "info.pickle", "rb") as f:
            info = pickle.load(f)
        terrain = Terrain(
            scene_seed,
            task=task,
            on_the_fly_asset_folder=output_folder / "assets",
            height_offset=info["height_offset"],
            whole_bbox=info["whole_bbox"],
        )

        terrain.fine_terrain(
            output_folder,
            cameras=[c for rig in camera_rigs for c in rig.children],
            optimize_terrain_diskusage=optimize_terrain_diskusage,
        )

    group_collections()

    # DancingThings (configs_indoor/dancing_things.gin): camera flight, rigid motion and SPD deformation of the movers and the cell's procedural textures.
    if Task.Populate in task and dancing_things:
        random.seed(int_hash((scene_seed, "animate")))
        np.random.seed(int_hash((scene_seed, "animate")))
        animate(camera_rigs, spd_seed=int_hash((scene_seed, "spd_deform")))
        if simpleproc_style_textures:
            textures.apply()
        if sky:
            sky_cell.apply(camera_rigs, output_folder)

    if input_folder is not None and input_folder != output_folder:
        for mesh in os.listdir(input_folder):
            if (
                mesh.endswith(".glb") or mesh.endswith(".b_displacement.npy")
            ) and not os.path.islink(output_folder / mesh):
                os.symlink(input_folder / mesh, output_folder / mesh)
    if Task.Coarse in task or Task.Populate in task or Task.FineTerrain in task:
        with Timer("Writing output blendfile"):
            logging.info(
                f"Writing output blendfile to {output_folder / output_blend_name}"
            )
            if optimize_terrain_diskusage and task == [Task.FineTerrain]:
                os.symlink(
                    input_folder / output_blend_name, output_folder / output_blend_name
                )
            else:
                _save_scene(output_folder / output_blend_name)

        tag_system.save_tag(path=str(output_folder / "MaskTag.json"))

        with (output_folder / "version.txt").open("w") as f:
            f.write(f"{infinigen.__version__}\n")

        with (output_folder / "polycounts.txt").open("w") as f:
            save_polycounts(f)

    for col in bpy.data.collections["unique_assets"].children:
        col.hide_viewport = False

    if need_terrain_processing and (
        Task.Render in task
        or Task.RenderEevee in task
        or Task.GroundTruth in task
        or Task.MeshSave in task
        or Task.Export in task
    ):
        terrain = Terrain(
            scene_seed,
            task=task,
            on_the_fly_asset_folder=output_folder / "assets",
        )
        if optimize_terrain_diskusage:
            terrain.load_glb(output_folder)

    if Task.Render in task or Task.GroundTruth in task:
        render(
            scene_seed,
            output_folder=output_folder,
            camera=active_camera,
            resample_idx=resample_idx,
        )

    if Task.RenderEevee in task:
        render_eevee(
            scene_seed,
            output_folder=output_folder,
            camera=active_camera,
            resample_idx=resample_idx,
            frame_range=frame_range,
        )

    if Task.Export in task:
        export_scene(input_folder / output_blend_name, output_folder)

    if Task.MeshSave in task:
        save_meshes(
            scene_seed,
            output_folder=output_folder,
            cameras=[c for rig in camera_rigs for c in rig.children],
            frame_range=frame_range,
            point_trajectory_src_frame=point_trajectory_src_frame,
        )


def main(input_folder, output_folder, scene_seed, task, task_uniqname, **kwargs):
    version_req = ["4.2.0"]
    assert bpy.app.version_string in version_req, (
        f"You are using blender={bpy.app.version_string} which is "
        f"not supported. Please use {version_req}"
    )
    logger.info(f"infinigen version {infinigen.__version__}")
    logger.info(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    if input_folder is not None:
        input_folder = Path(input_folder).absolute()
    output_folder = Path(output_folder).absolute()
    output_folder.mkdir(exist_ok=True, parents=True)

    if task_uniqname is not None:
        create_text_file(filename=f"START_{task_uniqname}")

    with Timer("MAIN TOTAL"):
        execute_tasks(
            input_folder=input_folder,
            output_folder=output_folder,
            task=task,
            scene_seed=scene_seed,
            **kwargs,
        )

    if task_uniqname is not None:
        create_text_file(filename=f"FINISH_{task_uniqname}")
        create_text_file(
            filename=f"operative_gin_{task_uniqname}.txt",
            text=gin.operative_config_str(),
        )

    os._exit(0)
