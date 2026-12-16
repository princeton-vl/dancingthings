from __future__ import annotations

from typing import Optional, Set, Tuple

import bmesh
import bpy
from mathutils import Vector


# ======================= UV helpers & re-wiring ==========================

_TEX_NODE_TYPES = {
    "TEX_IMAGE",
    "TEX_NOISE",
    "TEX_MUSGRAVE",
    "TEX_VORONOI",
    "TEX_WAVE",
    "TEX_BRICK",
    "TEX_CHECKER",
    "TEX_GRADIENT",
    "TEX_MAGIC",
    "TEX_WHITE_NOISE",
}
_TILE_HINT_NODE_TYPES = {
    "TEX_BRICK",
    "TEX_CHECKER",
    "TEX_WAVE",
    "TEX_VORONOI",
    "TEX_MUSGRAVE",
}
_IMAGE_NODE_TYPES = {"TEX_IMAGE"}
_UV_HINT_NODE_TYPES = {"UVMAP"}
_PASS_THROUGH_TYPES = {"REROUTE"}
_MAPPING_TYPES = {"MAPPING"}


def _ensure_single_user_mesh(obj: bpy.types.Object) -> None:
    """Give the object its own mesh copy if shared."""
    if obj.type == "MESH" and getattr(obj.data, "users", 1) > 1:
        obj.data = obj.data.copy()


def _is_wall_like(obj: bpy.types.Object) -> bool:
    """True if the object name or collection says wall."""
    nm = obj.name.lower()
    if nm.endswith(".wall") or ".wall" in nm:
        return True
    for c in obj.users_collection:
        if c.name.lower() == "wall":
            return True
    return False


def _mesh_has_uvs(obj: bpy.types.Object) -> bool:
    """True if the mesh already has a UV layer."""
    return bool(
        obj.type == "MESH"
        and obj.data
        and obj.data.uv_layers
        and len(obj.data.uv_layers) > 0
    )


def _bbox_object_axes(
    obj: bpy.types.Object,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Return (mins, extents) in OBJECT space from bound_box."""
    bb = [Vector(corner) for corner in getattr(obj, "bound_box", [])]
    if not bb:
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    xs = [p.x for p in bb]
    ys = [p.y for p in bb]
    zs = [p.z for p in bb]
    mins = (min(xs), min(ys), min(zs))
    exts = (max(xs) - mins[0], max(ys) - mins[1], max(zs) - mins[2])
    exts = tuple(max(1e-9, e) for e in exts)  # Avoid degeneracy
    return mins, exts


def _choose_planar_axes(extents: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Return (drop_axis, keep0, keep1). Drop the smallest extent axis (projection normal)."""
    drop = int(min(range(3), key=lambda i: extents[i]))
    keep = [i for i in range(3) if i != drop]
    return drop, keep[0], keep[1]


def _scan_material_usage(
    obj: bpy.types.Object,
) -> Tuple[bool, bool, bool, bool, bool, int, int]:
    """Look across all materials (object and mesh children).
    Returns:
      has_image, has_tile_like, has_uvmap_node, looks_hex, looks_wood_bark,
      texcoord_nodes, newgeo_nodes
    """
    has_image = False
    has_tile = False
    has_uvmap_node = False
    looks_hex = False
    looks_wood_bark = False
    texcoord_nodes = 0
    newgeo_nodes = 0

    def _walk_meshes(o):
        """Yield the object and all its mesh descendants."""
        if o.type == "MESH":
            yield o
        for ch in o.children:
            yield from _walk_meshes(ch)

    for mobj in _walk_meshes(obj):
        for slot in mobj.material_slots or []:
            mat = slot.material
            if not (mat and mat.use_nodes and mat.node_tree):
                continue
            nt = mat.node_tree
            mname = (mat.name or "").lower()
            # name hints
            if any(k in mname for k in ("hex", "hexagon", "tile")):
                looks_hex = True
            if any(k in mname for k in ("bark", "birch", "wood")):
                looks_wood_bark = True
            for n in nt.nodes:
                t = getattr(n, "type", "")
                if t in _IMAGE_NODE_TYPES and getattr(n, "image", None):
                    has_image = True
                if t in _TEX_NODE_TYPES and t in _TILE_HINT_NODE_TYPES:
                    has_tile = True
                if t in _UV_HINT_NODE_TYPES:
                    has_uvmap_node = True
                if t == "GROUP":
                    try:
                        nn = (n.node_tree.name or "").lower()
                        if "hex" in nn or "hexagon" in nn or "tile" in nn:
                            looks_hex = True
                        if any(k in nn for k in ("bark", "birch", "wood")):
                            looks_wood_bark = True
                    except Exception:
                        pass
                if t == "TEX_COORD":
                    texcoord_nodes += 1
                if t == "NEW_GEOMETRY":
                    newgeo_nodes += 1

    return (
        has_image,
        has_tile,
        has_uvmap_node,
        looks_hex,
        looks_wood_bark,
        texcoord_nodes,
        newgeo_nodes,
    )


def _decide_wall_uv_mode(mobj: bpy.types.Object, default_planar: bool = True) -> str:
    """Choose planar bake or keep existing wall UVs."""
    has_image, has_tile, has_uvmap_node, *_ = _scan_material_usage(mobj)
    has_uvs = _mesh_has_uvs(mobj)
    if has_image and has_uvs:
        return "keep"
    if has_tile or not has_uvs:
        return "planar"
    if has_uvmap_node and has_uvs:
        return "keep"
    return "planar" if default_planar else "keep"


def _bake_planar_uv(
    obj: bpy.types.Object, uv_name: str = "SYNC_UV"
) -> Tuple[
    str, Tuple[int, int, int], Tuple[float, float, float], Tuple[float, float, float]
]:
    """Write a planar UV from object-space coordinates."""
    if obj.type != "MESH" or obj.data is None:
        return uv_name, (2, 0, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    _ensure_single_user_mesh(obj)

    me = obj.data
    uvlayer = me.uv_layers.get(uv_name) or me.uv_layers.new(name=uv_name)
    me.uv_layers.active = uvlayer

    mins, exts = _bbox_object_axes(obj)
    drop, k0, k1 = _choose_planar_axes(exts)
    scale0 = exts[k0]
    scale1 = exts[k1]
    base = [mins[0], mins[1], mins[2]]

    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)

    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co  # object space
            comps = [co.x, co.y, co.z]
            u = (comps[k0] - base[k0]) / max(1e-9, scale0)
            v = (comps[k1] - base[k1]) / max(1e-9, scale1)
            loop[uv_layer].uv = (u, v)

    bm.to_mesh(me)
    bm.free()
    return uv_name, (drop, k0, k1), mins, exts


def _ensure_uv_layer_on_mesh(
    obj: bpy.types.Object, unwrap_if_missing_uv: bool = False
) -> Optional[str]:
    """Create a UV layer, optionally unwrap, if missing."""
    if obj.type != "MESH" or obj.data is None:
        return None
    me = obj.data
    if not me.uv_layers:
        uv = me.uv_layers.new(name="UVMap")
        me.uv_layers.active = uv
        if unwrap_if_missing_uv:
            try:
                if bpy.context.object and bpy.context.object.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
                for o in bpy.context.selected_objects:
                    o.select_set(False)
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=66.0, island_margin=0.02)
                bpy.ops.object.mode_set(mode="OBJECT")
            except Exception:
                pass
    else:
        me.uv_layers.active_index = 0
    return me.uv_layers.active.name


def _ensure_uvmap_node(
    ntree: bpy.types.NodeTree, uv_name: Optional[str]
) -> bpy.types.Node:
    """Add or repoint a UV Map node to uv_name."""
    nodes = [n for n in ntree.nodes if n.type == "UVMAP"]
    if not nodes:
        node = ntree.nodes.new("ShaderNodeUVMap")
        node.label = "UV_SYNC"
        nodes = [node]
    for node in nodes:
        try:
            if uv_name:
                node.uv_map = uv_name
        except Exception:
            pass
    return nodes[0]


def _connect_replace(ntree: bpy.types.NodeTree, from_socket, to_socket) -> None:
    """Link two sockets, dropping any existing input link."""
    try:
        for l in list(to_socket.links):
            ntree.links.remove(l)
        ntree.links.new(from_socket, to_socket)
    except Exception:
        pass


def _trace_upstream(socket, max_hops=32):
    """Follow Mapping/Reroute links back to the source node."""
    chain = []
    mapping_node = None
    cur = socket
    hops = 0
    while cur is not None and hops < max_hops:
        hops += 1
        lk = cur.links[0] if getattr(cur, "is_linked", False) and cur.links else None
        if lk is None:
            break
        src = lk.from_socket
        src_node = src.node
        chain.append(src_node)
        if src_node.type in _MAPPING_TYPES:
            mapping_node = src_node  # track outermost (last) mapping to preserve inner ones
            cur = src_node.inputs.get("Vector", None)
            continue
        if src_node.type in _PASS_THROUGH_TYPES:
            cur = src_node.inputs.get("Input", None)
            continue
        return mapping_node, src_node, chain
    return mapping_node, None, chain


def _get_or_make_uv_to_object_proxy(
    nt: bpy.types.NodeTree,
    uv_node: bpy.types.Node,
    mins,
    exts,
    k0,
    k1,
    name_suffix="UV_TO_OBJ",
) -> bpy.types.Node:
    """Mapping node scaling the UV back to object coordinates."""
    # Reuse if present
    for n in nt.nodes:
        if n.type == "MAPPING" and (n.label or "").startswith(name_suffix):
            return n

    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.label = f"{name_suffix}"
    mapn.inputs["Location"].default_value = (float(mins[k0]), float(mins[k1]), 0.0)
    mapn.inputs["Rotation"].default_value = (0.0, 0.0, 0.0)
    mapn.inputs["Scale"].default_value = (float(exts[k0]), float(exts[k1]), 1.0)

    try:
        nt.links.new(
            uv_node.outputs.get("UV", uv_node.outputs[0]), mapn.inputs["Vector"]
        )
    except Exception:
        pass
    return mapn


def _rewire_texcoord_outputs_to_proxy(
    nt: bpy.types.NodeTree, proxy_node: bpy.types.Node, uv_node: bpy.types.Node = None
) -> int:
    """Route Texture Coordinate outputs through proxy or UV node."""
    count = 0
    for tc in [n for n in nt.nodes if n.type == "TEX_COORD"]:
        for out_name in ("Object", "Generated", "UV"):
            out = tc.outputs.get(out_name)
            if out is None:
                continue
            target = uv_node.outputs.get("UV") if out_name == "UV" and uv_node else proxy_node.outputs.get("Vector")
            if target is None:
                continue
            links = list(out.links)
            for lk in links:
                dst = lk.to_socket
                try:
                    nt.links.remove(lk)
                    nt.links.new(target, dst)
                    count += 1
                except Exception:
                    pass
    return count


def _rewire_new_geometry_position_to_proxy(
    nt: bpy.types.NodeTree, proxy_node: bpy.types.Node
) -> int:
    """Route Geometry Position outputs through the proxy."""
    count = 0
    for ng in [n for n in nt.nodes if n.type == "NEW_GEOMETRY"]:
        out = ng.outputs.get("Position")
        if out is None:
            continue
        links = list(out.links)
        for lk in links:
            dst = lk.to_socket
            try:
                nt.links.remove(lk)
                nt.links.new(proxy_node.outputs.get("Vector"), dst)
                count += 1
            except Exception:
                pass
    return count


def _rewire_attribute_initial_position_to_position(nt: bpy.types.NodeTree) -> int:
    """Replace initial_position attributes with Geometry Position."""
    # Ensure we have a New Geometry node providing Position
    newgeo = next((n for n in nt.nodes if n.type == "NEW_GEOMETRY"), None)
    if newgeo is None:
        newgeo = nt.nodes.new("ShaderNodeNewGeometry")
        newgeo.label = "POS_SYNC"
        try:
            newgeo.location = (-520.0, 540.0)
        except Exception:
            pass

    pos_out = newgeo.outputs.get("Position")
    if pos_out is None:
        return 0

    rewired = 0
    for attr in [n for n in nt.nodes if n.type == "ATTRIBUTE"]:
        try:
            aname = (
                getattr(attr, "attribute_name", "")
                or getattr(attr, "attribute", "")
                or ""
            ).lower()
        except Exception:
            aname = ""
        if aname in {
            "initial_position",
            "initialposition",
        }:
            out = attr.outputs.get("Vector") or attr.outputs.get("Color")
            if out is None:
                continue
            for lk in list(out.links):
                dst = lk.to_socket
                try:
                    nt.links.remove(lk)
                    nt.links.new(pos_out, dst)
                    rewired += 1
                except Exception:
                    pass
    return rewired


def _is_rest_position_attribute(node: bpy.types.Node) -> bool:
    """True if the node reads a rest_position attribute."""
    if getattr(node, "type", "") != "ATTRIBUTE":
        return False
    try:
        aname = (
            getattr(node, "attribute_name", "")
            or getattr(node, "attribute", "")
            or ""
        ).lower()
    except Exception:
        return False
    return aname in {"rest_position", "restpos", "restposition"}


def _zero_time_inputs_safely(node: bpy.types.Node, names=("W", "Phase Offset")) -> None:
    """Remove drivers if present and zero time-like inputs to prevent drift."""
    for nm in names:
        inp = node.inputs.get(nm)
        if inp is None:
            continue
        try:
            inp.driver_remove("default_value")
        except Exception:
            pass
        try:
            inp.default_value = 0.0
        except Exception:
            pass


def _retarget_node_tree_core(
    nt: bpy.types.NodeTree,
    uv_name: Optional[str],
    *,
    force_replace_existing: bool = True,
    tiles_safe_3d: bool = True,
    aggressive_texcoord_rewire: bool = False,
    rewire_newgeo_position: bool = True,
    enable_coord_proxy: bool = True,
    mins=(0.0, 0.0, 0.0),
    exts=(1.0, 1.0, 1.0),
    k0: int = 0,
    k1: int = 1,
    _visited: Optional[Set[int]] = None,
) -> None:
    """Apply all fixes to this node tree and recurse into nested Group nodes."""
    if nt is None:
        return
    if _visited is None:
        _visited = set()
    key = id(nt)
    if key in _visited:
        return
    _visited.add(key)

    uv_node = _ensure_uvmap_node(nt, uv_name)

    for n in list(nt.nodes):
        ntype = getattr(n, "type", "")

        if ntype in _TEX_NODE_TYPES:
            vec_in = n.inputs.get("Vector", None)
            if vec_in is not None:
                if vec_in.is_linked:
                    mapping_node, _root, _chain = _trace_upstream(vec_in)
                    if _is_rest_position_attribute(_root):
                        continue
                    if mapping_node is not None and mapping_node.inputs.get("Vector"):
                        if force_replace_existing:
                            _connect_replace(
                                nt,
                                uv_node.outputs.get("UV", uv_node.outputs[0]),
                                mapping_node.inputs["Vector"],
                            )
                    elif aggressive_texcoord_rewire:
                        _connect_replace(
                            nt, uv_node.outputs.get("UV", uv_node.outputs[0]), vec_in
                        )
                else:
                    _connect_replace(
                        nt, uv_node.outputs.get("UV", uv_node.outputs[0]), vec_in
                    )

        if tiles_safe_3d:
            try:
                if ntype == "TEX_NOISE":
                    n.noise_dimensions = "3D"
                    _zero_time_inputs_safely(n, ("W",))
                elif ntype == "TEX_MUSGRAVE":
                    n.musgrave_dimensions = "3D"
                    _zero_time_inputs_safely(n, ("W",))
                elif ntype == "TEX_VORONOI":
                    try:
                        n.voronoi_dimensions = "3D"
                    except Exception:
                        pass
                    _zero_time_inputs_safely(n, ("W",))
                elif ntype == "TEX_WAVE":
                    _zero_time_inputs_safely(n, ("Phase Offset",))
            except Exception:
                pass

    if enable_coord_proxy:
        proxy = _get_or_make_uv_to_object_proxy(
            nt, uv_node, mins, exts, k0, k1, name_suffix="UV_TO_OBJ"
        )
        _rewire_texcoord_outputs_to_proxy(nt, proxy, uv_node)
        if rewire_newgeo_position:
            _rewire_new_geometry_position_to_proxy(nt, proxy)

    _rewire_attribute_initial_position_to_position(nt)

    for n in list(nt.nodes):
        if n.type == "GROUP":
            sub = getattr(n, "node_tree", None)
            if sub:
                _retarget_node_tree_core(
                    sub,
                    uv_name,
                    force_replace_existing=force_replace_existing,
                    tiles_safe_3d=tiles_safe_3d,
                    aggressive_texcoord_rewire=aggressive_texcoord_rewire,
                    rewire_newgeo_position=rewire_newgeo_position,
                    enable_coord_proxy=enable_coord_proxy,
                    mins=mins,
                    exts=exts,
                    k0=k0,
                    k1=k1,
                    _visited=_visited,
                )


def _walk_meshes(obj):
    """Yield the object and all its mesh descendants."""
    if obj.type == "MESH":
        yield obj
    for ch in obj.children:
        yield from _walk_meshes(ch)


def _retarget_material_slots(slots, uv_name, seen, y_location=420.0, **kwargs):
    """Retarget every not-yet-seen material in the slots."""
    for slot in slots or []:
        mat = slot.material
        if not (mat and mat.use_nodes and mat.node_tree):
            continue
        key = (mat.name, id(mat.node_tree))
        if key in seen:
            continue
        seen.add(key)
        _retarget_node_tree_core(mat.node_tree, uv_name, **kwargs)
        try:
            for n in mat.node_tree.nodes:
                if n.type == "MAPPING" and (n.label or "").startswith("UV_TO_OBJ"):
                    n.location = (-420.0, y_location)
                    break
        except Exception:
            pass


def retarget_materials_on_object_to_uv(
    obj: bpy.types.Object,
    anchor: Optional[
        bpy.types.Object
    ] = None,  # kept for API parity; not used for UV mapping
    *,
    force_replace_existing: bool = True,
    ensure_uv: bool = True,
    unwrap_if_missing_uv: bool = False,
    wall_planar_uv="auto",  # "auto" | True | False
    tiles_safe_3d: bool = True,
    aggressive_texcoord_rewire: bool = False,
    hex_tile_fix: str | bool = "auto",
    wood_bark_fix: str | bool = "auto",
    rewire_newgeo_position: bool = True,
    force_coord_proxy: bool = True,
    **_ignored_kwargs,
) -> None:
    """Per-object UV bake and retarget (animate_walls path)."""
    # Per-object axes/mins/extents (used if we build UV→object proxies)
    mins_obj, exts_obj = _bbox_object_axes(obj)
    _drop, k0_obj, k1_obj = _choose_planar_axes(exts_obj)

    # Object-level scan to decide fixes
    (
        has_image,
        has_tile_like,
        has_uvnode,
        looks_hex,
        looks_wood_bark,
        texcoord_nodes,
        newgeo_nodes,
    ) = _scan_material_usage(obj)

    # Hex decision
    if hex_tile_fix == "auto":
        enable_hex_fix = bool(looks_hex or has_tile_like)
    else:
        enable_hex_fix = bool(hex_tile_fix)

    # Wood/bark/birch decision
    if wood_bark_fix == "auto":
        coord_heavy = (texcoord_nodes + newgeo_nodes) > 0
        enable_wood_bark_fix = bool(looks_wood_bark or (coord_heavy and not has_image))
    else:
        enable_wood_bark_fix = bool(wood_bark_fix)

    enable_coord_proxy = bool(
        force_coord_proxy or enable_hex_fix or enable_wood_bark_fix
    )

    seen_materials = set()
    for mobj in _walk_meshes(obj):
        use_planar = False
        if _is_wall_like(mobj):
            if wall_planar_uv == "auto":
                use_planar = _decide_wall_uv_mode(mobj) == "planar"
            else:
                use_planar = bool(wall_planar_uv)

        if use_planar:
            uv_name, (_dropA, k0A, k1A), minsA, extsA = _bake_planar_uv(
                mobj, uv_name="SYNC_UV"
            )
            mins_use, exts_use, k0_use, k1_use = minsA, extsA, k0A, k1A
        else:
            uv_name = (
                _ensure_uv_layer_on_mesh(
                    mobj, unwrap_if_missing_uv=unwrap_if_missing_uv
                )
                if ensure_uv
                else None
            )
            mins_use, exts_use, k0_use, k1_use = mins_obj, exts_obj, k0_obj, k1_obj

        _retarget_material_slots(
            mobj.material_slots,
            uv_name,
            seen_materials,
            force_replace_existing=force_replace_existing,
            tiles_safe_3d=tiles_safe_3d,
            aggressive_texcoord_rewire=aggressive_texcoord_rewire,
            rewire_newgeo_position=rewire_newgeo_position,
            enable_coord_proxy=enable_coord_proxy,
            mins=mins_use,
            exts=exts_use,
            k0=k0_use,
            k1=k1_use,
        )


def _union_bbox_world(
    objs,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Union bbox in WORLD space across objs. Returns (mins, exts)."""
    from math import inf

    mins = [inf, inf, inf]
    maxs = [-inf, -inf, -inf]
    any_pt = False
    for o in objs:
        if not getattr(o, "type", "") == "MESH" or o.data is None:
            continue
        for corner in getattr(o, "bound_box", []):
            p = o.matrix_world @ Vector(corner)
            mins[0] = min(mins[0], p.x)
            maxs[0] = max(maxs[0], p.x)
            mins[1] = min(mins[1], p.y)
            maxs[1] = max(maxs[1], p.y)
            mins[2] = min(mins[2], p.z)
            maxs[2] = max(maxs[2], p.z)
            any_pt = True
    if not any_pt:
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    exts = (maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2])
    exts = tuple(max(1e-9, e) for e in exts)
    return tuple(mins), exts


def _bake_shared_planar_uv(objs, uv_name: str, mins, exts, drop_keep=(2, 0, 1)) -> str:
    """Write one scene-wide planar UV onto every mesh."""
    drop, k0, k1 = drop_keep
    for obj in objs:
        if obj.type != "MESH" or obj.data is None:
            continue
        _ensure_single_user_mesh(obj)
        me = obj.data
        uvlayer = me.uv_layers.get(uv_name) or me.uv_layers.new(name=uv_name)
        me.uv_layers.active = uvlayer

        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)

        for face in bm.faces:
            for loop in face.loops:
                wco = obj.matrix_world @ loop.vert.co
                comps = [wco.x, wco.y, wco.z]
                u = (comps[k0] - mins[k0]) / max(1e-9, exts[k0])
                v = (comps[k1] - mins[k1]) / max(1e-9, exts[k1])
                loop[uv_layer].uv = (u, v)

        bm.to_mesh(me)
        bm.free()
    return uv_name


def retarget_materials_on_objects_to_uv(
    objs: list[bpy.types.Object],
    *,
    uv_name: str = "SYNC_UV_GROUP",
    ensure_uv: bool = True,
    bake_planar_uv: bool = True,
    unwrap_if_missing_uv: bool = False,  # <-- added for API parity
    wall_planar_uv: str | bool = "auto",  # <-- accepted but unused in group mode
    tiles_safe_3d: bool = True,
    aggressive_texcoord_rewire: bool = True,
    rewire_newgeo_position: bool = True,
    force_coord_proxy: bool = True,
    **_ignored_kwargs,  # <-- swallow any extra kwargs safely
) -> None:
    """Scene-wide: shared UV bake, then retarget all materials."""
    objs = [o for o in objs if getattr(o, "type", "") == "MESH" and o.data]
    if not objs:
        return

    mins, exts = _union_bbox_world(objs)
    drop, k0, k1 = _choose_planar_axes(exts)

    if ensure_uv and bake_planar_uv:
        _bake_shared_planar_uv(objs, uv_name, mins, exts, (drop, k0, k1))
    elif ensure_uv:
        for o in objs:
            _ensure_uv_layer_on_mesh(o, unwrap_if_missing_uv=unwrap_if_missing_uv)

    seen_mats = set()
    for obj in objs:
        _retarget_material_slots(
            obj.material_slots,
            uv_name,
            seen_mats,
            y_location=640.0,
            force_replace_existing=True,
            tiles_safe_3d=tiles_safe_3d,
            aggressive_texcoord_rewire=aggressive_texcoord_rewire,
            rewire_newgeo_position=rewire_newgeo_position,
            enable_coord_proxy=force_coord_proxy,
            mins=mins,
            exts=exts,
            k0=k0,
            k1=k1,
        )


__all__ = [
    "retarget_materials_on_object_to_uv",
    "retarget_materials_on_objects_to_uv",
]
