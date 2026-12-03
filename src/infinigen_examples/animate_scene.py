import faulthandler
faulthandler.enable()
import logging
import gin
import bpy
import numpy as np
from mathutils import Vector
from infinigen.core.util import blender as butil
from infinigen.core.placement import animation_policy
from infinigen.core.util.random import random_general
from mathutils.bvhtree import BVHTree
from infinigen_examples.spd import spd_deform
from infinigen.assets.composition.material_sync import (
    retarget_materials_on_object_to_uv,
    retarget_materials_on_objects_to_uv,
)
from infinigen.assets.composition.material_utils import (
    disable_glass_bsdf,
    disable_glass_transmission,
    disable_mirror_specular,
)
import bmesh
import random

logger = logging.getLogger(__name__)


def unhide_collection_and_children(collection):
    collection.hide_viewport = False
    for child_coll in collection.children:
        unhide_collection_and_children(child_coll)
    for obj in collection.objects:
        obj.hide_viewport = False


def is_directly_dynamic(obj):
    if obj.constraints is not None and len(obj.constraints) > 0:
        return True
    if obj.animation_data is not None and obj.animation_data.action is not None:
        return True
    for modifier in obj.modifiers:
        if modifier.type == "NODES":
            if modifier.node_group.animation_data is not None:
                return True
        elif modifier.type == "ARMATURE":
            return True
    for coll in obj.users_collection:
        if coll.name.startswith("particleassets:"):
            return True
    return False


def is_invisible(obj):
    invisibles = ["liquid", "atmosphere", "emitter("]
    return any(obj.name.startswith(s) for s in invisibles)


def find_parent_collection(child_coll):
    for coll in bpy.data.collections:
        if child_coll.name in coll.children.keys():
            return coll
    return None


def is_effectively_visible(obj):
    if obj.hide_viewport:
        return False
    for coll in obj.users_collection:
        while coll is not None:
            if coll.hide_viewport:
                return False
            coll = find_parent_collection(coll)
    return True


def has_geometry_data(obj):
    return obj.type == 'MESH' and obj.data is not None and len(obj.data.vertices) > 0


_STRUCTURAL_SUFFIXES = (".floor", ".wall", ".ceiling")


def _is_structural(obj):
    return any(obj.name.endswith(s) for s in _STRUCTURAL_SUFFIXES)


def _is_obstacle(obj):
    return obj.name.startswith("WindowFactory(") or "DoorFactory(" in obj.name


def is_candidate(obj):
    if not is_effectively_visible(obj):
        return False
    if is_invisible(obj):
        return False
    if is_directly_dynamic(obj):
        return False
    for coll in obj.users_collection:
        if coll.name == "terrain":
            return False
    if not has_geometry_data(obj):
        return False
    if obj.name.startswith("scatter:"):
        return False
    for coll in obj.users_collection:
        if coll.name.startswith("assets:"):
            return False
    if obj.name.startswith("Tree."):
        return False
    if obj.name.startswith("WindowFactory(") or "DoorFactory(" in obj.name:
        return False
    if _is_structural(obj):
        return False
    if obj.name.startswith("skirtingboard_support") or obj.name.startswith("skirtingboard_ceiling"):
        return False
    if obj.name.startswith("HumanFactory("):
        return False
    if "exterior" in obj.name:
        return False
    if "hoof_parent_temp" in obj.name:
        return False
    return True


def _world_loc(obj):
    # obj.location is local for parented objects; parent.matrix_world is stable
    # (we never move the parent) so this gives correct world position.
    if obj.parent is not None:
        return obj.parent.matrix_world @ obj.location
    return Vector(obj.location)


_BBOX_TRIS = [
    (0,1,2), (0,2,3), (4,5,6), (4,6,7),
    (0,1,5), (0,5,4), (2,3,7), (2,7,6),
    (0,3,7), (0,7,4), (1,2,6), (1,6,5),
]


def collision_free_check(obj, structural_bvh, margin=0.2, verbose=False):
    rot_scale = obj.matrix_world.to_3x3()
    loc = _world_loc(obj)
    corners = [rot_scale @ Vector(c) + loc for c in obj.bound_box]
    center = sum(corners, Vector((0.0, 0.0, 0.0))) / 8.0
    corners = [c + (c - center).normalized() * (-margin) for c in corners]
    bbox_bvh = BVHTree.FromPolygons(corners, _BBOX_TRIS)
    if bbox_bvh.overlap(structural_bvh):
        if verbose:
            print(f"  collision: {obj.name} bounding box overlaps structural geometry")
        return False
    return True


def build_indoor_bvh():
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm_all = bmesh.new()
    for obj in bpy.data.objects:
        if not _is_structural(obj):
            continue
        if obj.hide_viewport or obj.hide_get() or not has_geometry_data(obj):
            continue
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        if mesh is None:
            obj_eval.to_mesh_clear()
            continue
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.transform(obj_eval.matrix_world)
        tmp = bpy.data.meshes.new("_tmp_bvh")
        bm.to_mesh(tmp)
        bm.free()
        bm_all.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        obj_eval.to_mesh_clear()

    for obj in bpy.data.objects:
        if not _is_obstacle(obj):
            continue
        if obj.hide_viewport or obj.hide_get():
            continue
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        bm = bmesh.new()
        verts = [bm.verts.new(c) for c in corners]
        faces = [
            (0,1,2,3), (4,5,6,7),
            (0,1,5,4), (2,3,7,6),
            (0,3,7,4), (1,2,6,5),
        ]
        for f in faces:
            bm.faces.new([verts[i] for i in f])
        tmp = bpy.data.meshes.new("_tmp_obstacle")
        bm.to_mesh(tmp)
        bm.free()
        bm_all.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

    print(f"build_indoor_bvh: {len(bm_all.verts)} verts, {len(bm_all.faces)} faces")
    bvh = BVHTree.FromBMesh(bm_all)
    bm_all.free()
    return bvh


def _build_room_bounds():
    rooms = {}
    for obj in bpy.data.objects:
        if not obj.name.endswith('.floor'):
            continue
        if obj.hide_viewport or obj.hide_get() or not has_geometry_data(obj):
            continue
        room = obj.name.rsplit('.', 1)[0]
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        if room not in rooms:
            rooms[room] = [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]
        else:
            rooms[room][0][0] = min(rooms[room][0][0], min(xs))
            rooms[room][0][1] = min(rooms[room][0][1], min(ys))
            rooms[room][0][2] = min(rooms[room][0][2], min(zs))
            rooms[room][1][0] = max(rooms[room][1][0], max(xs))
            rooms[room][1][1] = max(rooms[room][1][1], max(ys))
            rooms[room][1][2] = max(rooms[room][1][2], max(zs))
    for obj in bpy.data.objects:
        if not (obj.name.endswith('.ceiling') or obj.name.endswith('.wall')):
            continue
        if obj.hide_viewport or obj.hide_get() or not has_geometry_data(obj):
            continue
        room = obj.name.rsplit('.', 1)[0]
        if room not in rooms:
            continue
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        zs = [c.z for c in corners]
        rooms[room][1][2] = max(rooms[room][1][2], max(zs))
    result = {room: (Vector(mn), Vector(mx)) for room, (mn, mx) in rooms.items()}
    for room, (mn, mx) in result.items():
        print(f"  room_bounds: {room} X=[{mn.x:.2f},{mx.x:.2f}] Y=[{mn.y:.2f},{mx.y:.2f}] Z=[{mn.z:.2f},{mx.z:.2f}]")
    return result


def _find_room_bounds(location, room_bounds):
    for room, (mn, mx) in room_bounds.items():
        if mn.x <= location.x <= mx.x and mn.y <= location.y <= mx.y:
            return mn, mx
    return None, None


def _within_room_bounds(loc, room_mn, room_mx):
    return (room_mn.x <= loc.x <= room_mx.x and
            room_mn.y <= loc.y <= room_mx.y and
            room_mn.z <= loc.z <= room_mx.z)


_room_bounds = None
_camera_objs = []


def _build_camera_bvh(margin=0.5):
    all_corners = []
    all_tris = []
    for cam in _camera_objs:
        center = Vector(cam.matrix_world.translation)
        offset = len(all_corners)
        corners = [center + Vector((sx*margin, sy*margin, sz*margin))
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        all_corners.extend(corners)
        all_tris.extend([i + offset for i in t] for t in _BBOX_TRIS)
    if not all_corners:
        return None
    return BVHTree.FromPolygons(all_corners, all_tris)


def _camera_collision_check(obj, camera_bvh):
    if camera_bvh is None:
        return True
    rot_scale = obj.matrix_world.to_3x3()
    loc = _world_loc(obj)
    corners = [rot_scale @ Vector(c) + loc for c in obj.bound_box]
    center = sum(corners, Vector((0.0, 0.0, 0.0))) / 8.0
    corners = [c + (c - center).normalized() * (-0.05) for c in corners]
    obj_bvh = BVHTree.FromPolygons(corners, _BBOX_TRIS)
    return not obj_bvh.overlap(camera_bvh)


@gin.configurable
def animate_object(
    obj,
    speed=("uniform", 0.2, 0.4),
    step_range=("clip_gaussian", 0.5, 0.5, 0.1, 1.0),
    validate_pose_stride=3,
    validate_pose_max_step_tries=50,
    max_full_retries=1,
    height_offset=("uniform", 0, 1.5),
    z_sampler=None,
    rot_vars=(5, 0, 5),
    structural_bvh=None,
):
    # Capture parent transform once. parent.matrix_world stays valid because we never
    # move the parent; only the child's location changes during trajectory building.
    parent_mw = obj.parent.matrix_world.copy() if obj.parent else None
    parent_mw_inv = parent_mw.inverted() if parent_mw else None

    policy = animation_policy.AnimPolicyRandomWalkLookaround(
        speed=speed,
        step_range=step_range,
        yaw_sampler=("uniform", -180, 180),
        ignore_missed_rays=True,
        z_sampler=z_sampler,
        rot_vars=rot_vars,
    )
    original_location = obj.location.copy()
    original_world_loc = (parent_mw @ original_location) if parent_mw else original_location.copy()

    room_mn, room_mx = (
        _find_room_bounds(original_world_loc, _room_bounds)
        if _room_bounds is not None else (None, None)
    )
    def validate(o):
        if not collision_free_check(o, structural_bvh):
            return False
        if room_mn is not None and not _within_room_bounds(_world_loc(o), room_mn, room_mx):
            return False
        if _camera_objs:
            camera_bvh = _build_camera_bvh()
            if not _camera_collision_check(o, camera_bvh):
                return False
        return True

    free_height = False
    for i in range(100):
        if i == 0:
            obj.location = original_location
        else:
            d = random_general(height_offset)
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, 2 * np.pi)
            world_target = original_world_loc + Vector((np.cos(theta) * d, np.sin(theta) * d, np.sin(phi) * d))
            obj.location = (parent_mw_inv @ world_target) if parent_mw_inv else world_target
        if validate(obj):
            free_height = True
            break

    if not free_height and room_mn is not None:
        print(f"  falling back to random room placement for {obj.name}")
        for i in range(500):
            world_target = Vector((
                np.random.uniform(room_mn.x, room_mx.x),
                np.random.uniform(room_mn.y, room_mx.y),
                np.random.uniform(room_mn.z, room_mx.z),
            ))
            obj.location = (parent_mw_inv @ world_target) if parent_mw_inv else world_target
            if collision_free_check(obj, structural_bvh):
                free_height = True
                break

    if not free_height:
        print("No free position found for", obj.name)
        return False
    try:
        animation_policy.animate_trajectory(
            obj=obj,
            bvh=structural_bvh,
            policy_func=policy,
            validate_pose_func=validate,
            stride=validate_pose_stride,
            fatal=True,
            verbose=False,
            max_step_tries=validate_pose_max_step_tries,
            max_full_retries=max_full_retries,
        )
    except:
        return False
    return True

def try_animate_object(obj, structural_bvh=None, n_frames=24, animation_mode="fly", spd_seed=0):
    print("try animating object", obj.name)
    obj_location = obj.location.copy()
    obj_rotation = obj.rotation_euler.copy()

    if animation_mode in ("fly", "fly_and_deform"):
        res = animate_object(obj, structural_bvh=structural_bvh)
        if not res:
            if obj.animation_data is not None:
                obj.animation_data_clear()
            obj.location = obj_location
            obj.rotation_euler = obj_rotation
            print("Error animating object", obj.name, "skipping")
            return False

    if animation_mode in ("deform", "fly_and_deform"):
        spd_deform(obj, n_frames=n_frames, seed=spd_seed)

    print("Animated object", obj.name, f"(mode={animation_mode})")
    return True


def as_is_seen():
    main_terrain = "OpaqueTerrain" if "OpaqueTerrain" in bpy.data.objects.keys() else "CollectiveTransparentTerrain"
    if main_terrain in bpy.data.objects.keys():
        bpy.data.objects[main_terrain].hide_viewport = False
        bpy.data.objects[f"{main_terrain}.inview_center"].hide_viewport = True
        bpy.data.objects[f"{main_terrain}.inview_inview"].hide_viewport = True
        bpy.data.objects[f"{main_terrain}.inview_near"].hide_viewport = True
    butil.get_collection("placeholders").hide_viewport = True
    butil.get_collection("colliders").hide_viewport = True
    unhide_collection_and_children(butil.get_collection("unique_assets"))
    unhide_collection_and_children(butil.get_collection("scatter"))
    bpy.context.view_layer.update()



def _animate_room_structure(n_frames=24, spd_seed=0):
    if not _room_bounds:
        return

    print(f"_animate_room_structure: rooms found: {list(_room_bounds.keys())}")

    # Find our room by raycasting downward from each camera in the scene.
    # The camera is always placed inside the target room, so the first hit
    # against a .floor object tells us the room name unambiguously.
    our_room = None
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.data.objects:
        if obj.type != 'CAMERA' and not obj.name.startswith('camrig') and not obj.name.startswith('camera_'):
            continue
        origin = obj.matrix_world.translation
        hit, _, _, _, hit_obj, _ = bpy.context.scene.ray_cast(depsgraph, origin, Vector((0, 0, -1)))
        if hit and hit_obj is not None and hit_obj.name.endswith('.floor'):
            our_room = hit_obj.name.rsplit('.', 1)[0]
            print(f"_animate_room_structure: camera '{obj.name}' hit '{hit_obj.name}' -> our_room='{our_room}'")
            break

    if our_room is None:
        extra_dirs = [
            Vector((0, 0, 1)), Vector((1, 0, 0)), Vector((-1, 0, 0)),
            Vector((0, 1, 0)), Vector((0, -1, 0)),
            Vector((1, 1, 0)).normalized(), Vector((-1, 1, 0)).normalized(),
            Vector((1, -1, 0)).normalized(), Vector((-1, -1, 0)).normalized(),
            Vector((1, 0, 1)).normalized(), Vector((-1, 0, 1)).normalized(),
            Vector((0, 1, 1)).normalized(), Vector((0, -1, 1)).normalized(),
        ]
        for obj in bpy.data.objects:
            if obj.type != 'CAMERA' and not obj.name.startswith('camrig') and not obj.name.startswith('camera_'):
                continue
            origin = obj.matrix_world.translation
            for d in extra_dirs:
                hit, _, _, _, hit_obj, _ = bpy.context.scene.ray_cast(depsgraph, origin, d)
                if hit and hit_obj is not None and any(hit_obj.name.endswith(s) for s in _STRUCTURAL_SUFFIXES):
                    our_room = hit_obj.name.rsplit('.', 1)[0]
                    print(f"_animate_room_structure: fallback ray dir={d} hit '{hit_obj.name}' -> our_room='{our_room}'")
                    break
            if our_room is not None:
                break
    print(f"_animate_room_structure: selected our_room='{our_room}'")

    # Delete structural objects that belong to other rooms.
    to_delete = [
        obj for obj in bpy.data.objects
        if (_is_structural(obj) or obj.name.endswith('.exterior'))
        and not obj.name.startswith(our_room + '.')
    ]
    print(f"_animate_room_structure: deleting {len(to_delete)} foreign structural objects: {[o.name for o in to_delete]}")
    for obj in to_delete:
        for child in list(obj.children):
            world_mat = child.matrix_world.copy()
            child.parent = None
            child.matrix_world = world_mat
        bpy.data.objects.remove(obj, do_unlink=True)

    # Delete all mesh objects whose center is outside the room bounds.
    # Use a tolerance to keep wall-embedded objects (doors, windows).
    room_mn, room_mx = _room_bounds[our_room]
    tol = 0.5
    def _within_room_bounds_tol(loc):
        return (room_mn.x - tol <= loc.x <= room_mx.x + tol and
                room_mn.y - tol <= loc.y <= room_mx.y + tol and
                room_mn.z - tol <= loc.z <= room_mx.z + tol)
    outside = [
        obj for obj in bpy.data.objects
        if obj.type == 'MESH'
        and not obj.name.startswith(our_room + '.')
        and not _within_room_bounds_tol(_world_loc(obj))
    ]
    print(f"_animate_room_structure: deleting {len(outside)} mesh objects outside room bounds")
    for obj in outside:
        for child in list(obj.children):
            world_mat = child.matrix_world.copy()
            child.parent = None
            child.matrix_world = world_mat
        bpy.data.objects.remove(obj, do_unlink=True)

    # Collect our room's structural + exterior objects.
    our_structural = [
        obj for obj in bpy.data.objects
        if obj.name.startswith(our_room + '.')
        and (_is_structural(obj) or obj.name.endswith('.exterior'))
        and has_geometry_data(obj)
        and not any(m.type == 'NODES' for m in obj.modifiers)
    ]

    if not our_structural:
        print(f"_animate_room_structure: no structural objects found for room {our_room}")
        return

    # Join all into one mesh so spd_deform uses a single shared lattice.
    for obj in our_structural:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = our_structural[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.select_set(False)
    print(f"_animate_room_structure: joined {len(our_structural)} structural objects, {len(joined.data.vertices)} verts before subdivide")
    if len(joined.data.vertices) < 1000:
        bpy.context.view_layer.objects.active = joined
        joined.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.subdivide(number_cuts=2)
        bpy.ops.object.mode_set(mode="OBJECT")
        joined.select_set(False)
        print(f"_animate_room_structure: {len(joined.data.vertices)} verts after subdivide")
    retarget_materials_on_object_to_uv(joined)
    spd_deform(joined, n_frames=n_frames, seed=spd_seed)


@gin.configurable
def animate(cam_rigs, dynamic_rigid_percentage=0, animation_mode="fly_and_deform", animate_walls=False, simplify_materials_for_flow=False, spd_seed=0):
    global _room_bounds, _camera_objs
    _camera_objs = [o for o in bpy.data.objects
                    if o.type == 'CAMERA' or o.name.startswith('camrig') or o.name.startswith('camera_')]
    # Reveal the scene exactly as it will be rendered (hide placeholders/colliders, unhide assets).
    as_is_seen()

    # BVH of walls/floors/ceilings for collision checks; room AABBs to clamp trajectories.
    structural_bvh = build_indoor_bvh()
    _room_bounds = _build_room_bounds()
    print(f"animate: built indoor BVH with {len([o for o in bpy.data.objects if _is_structural(o)])} structural objects, {len(_room_bounds)} rooms")

    # Retarget all mesh object materials to UV so textures stick during deformation.
    all_mesh_objs = [obj for obj in bpy.data.objects if obj.type == 'MESH']
    retarget_materials_on_objects_to_uv(all_mesh_objs)
    print(f"animate: retargeted materials on {len(all_mesh_objs)} mesh objects")

    if simplify_materials_for_flow:
        disable_glass_transmission()
        disable_glass_bsdf()
        disable_mirror_specular()
        print("animate: simplified materials for optical flow")

    # Filter to rigid objects that are not already animated, not structural, not scatter/terrain, etc.
    candidate_objs = [obj for obj in bpy.data.objects if is_candidate(obj)]
    n_to_animate = max(1, int(dynamic_rigid_percentage * len(candidate_objs)))
    selected_objs = random.sample(candidate_objs, min(n_to_animate, len(candidate_objs)))
    n_frames = bpy.context.scene.frame_end
    print(f"animate: animating {len(selected_objs)} / {len(candidate_objs)} rigid objects (mode={animation_mode})")
    for obj in selected_objs:
        try_animate_object(obj, structural_bvh=structural_bvh, n_frames=n_frames, animation_mode=animation_mode, spd_seed=spd_seed)

    if animate_walls:
        _animate_room_structure(n_frames=n_frames, spd_seed=spd_seed)

    # Ensure all meshes render with textures
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            obj.display_type = 'TEXTURED'
