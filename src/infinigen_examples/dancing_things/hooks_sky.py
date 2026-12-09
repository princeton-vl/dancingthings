"""dist6_sky: sky dome + open windows + (in some rooms) one big opening.  NEW FILE.

Imports cbsrc/fb030_hooks read-only (_scene_seed / _rng / _f).  Nothing in infinigen_internal, cbsrc,
distsrc or distsrc2 is written: like dyn_hooks it only wraps a Python attribute at import time.

WHERE: infinigen.core.execute_tasks.animate, which execute_tasks calls by module-global name in the
populate task, right before the blend is saved (the render / GT tasks then load that blend unchanged).
The wrapper calls the original first (textures, dynamics, SPD are already applied), then edits the scene:

  1. WINDOW GLASS DELETED.  Faces whose material is shader_window_glass* (one material slot inside each
     WindowFactory mesh) are removed, so windows are open holes.  Door glass is left alone.
  2. BIG OPENING (probability SKY_OPEN_P, default 0.5, seeded random.Random(f"{seed}|sky_open")).
     The camera's room = the room whose floor contains the camera for most frames.  For 20 frames a
     48x27 ray grid is cast from the baked camera into the room's wall / ceiling / floor meshes; every
     wall plane and the ceiling get  coverage = share of rays that hit it  and  clear = share of those
     rays that, continued outward, hit no other room within 200 m (an interior wall would only show the
     next room).  The sky share already visible (dome through the open windows) is MEASURED first by
     ray-casting the full scene; then the single plane or pair (SKY_MAXOPEN=2) whose added coverage*clear
     brings the total closest to SKY_TARGET (0.20) is opened, and the final share is measured again.
     SKY_FORCE=ceiling+wall: the ceiling plus the most-seen outside-facing wall; SKY_FORCE=all: the ceiling and all
     walls (planner choice kept in plan['planner_choice']).  Opening = delete that plane's wall faces (a 0.3 m
     slab, so window reveals go too) or the whole ceiling object, plus windows / doors / ceiling lamps
     sitting in it, plus the room's .exterior shell (only visible through the opening).
  3. SKY DOME (added before the opening is planned, so windows are included in the measurement).  A static UV sphere (192x96) of radius SKY_R (default 2000 m; camera clip and the GT far
     plane are both 10000 m) centred on the camera's mean position, normals inward.  It is an
     ordinary static mesh named "sky_dome" (not "atmosphere*"/"KoleClouds", which save_obj_and_instances
     deletes), in the scene collection, so save_meshes exports it and the GT gives sky pixels the
     correct (near rotation-only) flow.  At 2000 m the translation part is <= 0.07 px at 6 m/s.
     visible_shadow=False, so it casts no shadow into the room.
     SKY_MODE=hdri (required): the dome's Emission is one Poly Haven sky panorama (CC0, 4k
     equirect .hdr in SKY_HDRI_DIR, picked per scene with random.Random(f"{seed}|sky_hdri")), random z rotation,
     scaled so the mean of its sky half = logU(SKY_HDRI_LO=0.4, SKY_HDRI_HI=2.5) (SKY_HDRI_EXPO=logu), channels capped
     at SKY_HDRI_CAP=20x that (the sun would otherwise smear into large motion-blur streaks).
     SKY_MIRROR=1 + SKY_MIRROR_MARGIN_DEG: below the horizon look up the sky at the mirrored elevation, skipping the band
     within that many degrees above the horizon (sin elev = sin m + |z| (1 - sin m)), so treetops / roofs are never mirrored.
     SKY_HDRI_NIGHT_DIR + SKY_NIGHT_P: with probability SKY_NIGHT_P (seeded, "sky_night") a night panorama is used,
     with its own rule: no brightening, raw x U(SKY_NIGHT_LO=0.7, SKY_NIGHT_HI=1.0), sky mean floored at SKY_NIGHT_FLOOR=0.03.

A JSON record (sky_info.json) goes to the populate output folder.  The global RNG is never touched.
"""
import json
import logging
import math
import os
import sys

from . import hooks_common as FH

logger = logging.getLogger(__name__)
ROOM_COLS = ("room_wall", "room_ceiling", "room_floor", "room_exterior")


def _out_folder():
    for i, a in enumerate(sys.argv):
        if a == "--output_folder" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--output_folder="):
            return a.split("=", 1)[1]
    return None


def _world_mesh(obj, dg):
    import bmesh
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(obj.matrix_world)
    ev.to_mesh_clear()
    bm.faces.ensure_lookup_table()
    return bm


def delete_glass():
    import bmesh
    import bpy
    done, nf, objs = set(), 0, []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.data is None:
            continue
        idx = [i for i, s in enumerate(o.material_slots) if s.material and s.material.name.startswith("shader_window_glass")]
        if not idx:
            continue
        objs.append(o.name)
        if o.data.name in done:
            continue
        done.add(o.data.name)
        bm = bmesh.new(); bm.from_mesh(o.data)
        fs = [f for f in bm.faces if f.material_index in idx]; nf += len(fs)
        bmesh.ops.delete(bm, geom=fs, context="FACES")
        bm.to_mesh(o.data); bm.free(); o.data.update()
    return dict(glass_objects=len(objs), glass_faces_deleted=nf)


def _rooms():
    import bpy
    rooms = {}
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.users_collection:
            continue
        c = o.users_collection[0].name
        for k in ROOM_COLS:
            if c == f"unique_assets:{k}" and "." in o.name:
                rooms.setdefault(o.name.rsplit(".", 1)[0], {})[k.split("_")[1]] = o
    return rooms


def _cam_frames(cam, n=20):
    import bpy
    sc = bpy.context.scene
    f0, f1 = sc.frame_start, sc.frame_end
    fr = sorted({int(round(f0 + (f1 - f0) * i / max(n - 1, 1))) for i in range(n)})
    cur = sc.frame_current; out = []
    for f in fr:
        sc.frame_set(f); out.append(cam.matrix_world.copy())
    sc.frame_set(cur)
    return out


def plan_opening(cam, target, maxopen, base_share=0.0):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); sc = bpy.context.scene
    rooms = _rooms(); mats = _cam_frames(cam)
    # camera room = floor bbox containing the camera most often
    def inside(o, p):
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        return min(v.x for v in bb) <= p.x <= max(v.x for v in bb) and min(v.y for v in bb) <= p.y <= max(v.y for v in bb)
    votes = {r: sum(inside(d["floor"], m.translation) for m in mats) for r, d in rooms.items() if "floor" in d}
    room = max(votes, key=votes.get) if votes else None
    if room is None or votes[room] == 0 or "wall" not in rooms[room]:
        return dict(room=room, error="camera room not found"), None
    R = rooms[room]
    # room BVH with per-face group labels
    verts, tris, labels = [], [], []
    for part in ("wall", "ceiling", "floor"):
        if part not in R:
            continue
        bm = _world_mesh(R[part], dg)
        for f in bm.faces:
            n = f.normal; c = f.calc_center_median()
            if part == "wall" and abs(n.z) > 0.3:
                g = "wall-horizontal"                      # sills / tops: never a candidate
            elif part == "wall":
                nq = tuple(round(x, 1) + 0.0 for x in n)
                g = f"wall n={nq} d={round(n.dot(c), 1)}"
            else:
                g = part
            base = len(verts); verts += [v.co.copy() for v in f.verts]
            for k in range(1, len(f.verts) - 1):
                tris.append((base, base + k, base + k + 1)); labels.append(g)
        bm.free()
    bvh = BVHTree.FromPolygons(verts, tris)
    ov, ot = [], []
    for r, d in rooms.items():
        if r == room:
            continue
        for part, o in d.items():
            bm = _world_mesh(o, dg)
            for f in bm.faces:
                base = len(ov); ov += [v.co.copy() for v in f.verts]
                ot += [(base, base + k, base + k + 1) for k in range(1, len(f.verts) - 1)]
            bm.free()
    obvh = BVHTree.FromPolygons(ov, ot) if ot else None
    fr = cam.data.view_frame(scene=sc)                       # 4 corners, camera local
    xs, ys = 48, 27
    hit, clear, tot = {}, {}, 0
    for m in mats:
        o = m.translation; rot = m.to_3x3()
        for j in range(ys):
            for i in range(xs):
                u, v = (i + 0.5) / xs, (j + 0.5) / ys
                top = fr[3].lerp(fr[0], u); bot = fr[2].lerp(fr[1], u)
                d = (rot @ top.lerp(bot, v)).normalized()
                tot += 1
                loc, nrm, idx, dist = bvh.ray_cast(o, d)
                if idx is None:
                    continue
                g = labels[idx]; hit[g] = hit.get(g, 0) + 1
                blocked = obvh is not None and obvh.ray_cast(loc + d * 0.4, d, 200.0)[2] is not None
                if not blocked:
                    clear[g] = clear.get(g, 0) + 1
    stats = {g: dict(coverage=hit[g] / tot, clear=clear.get(g, 0) / hit[g], eff=clear.get(g, 0) / tot) for g in hit}
    cand = sorted([g for g in stats if g not in ("floor", "wall-horizontal") and stats[g]["eff"] > 0.01], key=lambda g: -stats[g]["eff"])[:6]
    opts = [[g] for g in cand] + [[a, b] for i, a in enumerate(cand) for b in cand[i + 1:]][: 0 if maxopen < 2 else None]
    best = min(opts, key=lambda o: abs(base_share + sum(stats[g]["eff"] for g in o) - target)) if opts else []
    if not best and "ceiling" in R:
        best = ["ceiling"]
    chosen, pred = best, base_share + sum(stats.get(g, {}).get("eff", 0.0) for g in best)
    return dict(room=room, votes=votes[room], n_frames=len(mats), planes=stats, chosen=chosen, predicted_sky=pred), R


def _remove(o):
    import bpy
    bpy.data.objects.remove(o, do_unlink=True)


def _cut_faces(w, pick):
    """deletes the faces of w whose world-space centre satisfies pick.  Returns the face count."""
    import bmesh
    mw = w.matrix_world
    bm = bmesh.new(); bm.from_mesh(w.data)
    sel = [f for f in bm.faces if pick(mw @ f.calc_center_median())]
    bmesh.ops.delete(bm, geom=sel, context="FACES"); bm.to_mesh(w.data); bm.free(); w.data.update()
    return len(sel)


def apply_opening(R, chosen):
    """chosen: 'ceiling', 'walls:all' (every wall of the camera room) and/or 'wall n=(..) d=..' planes.  Windows / doors
    in an opened wall, ceiling lamps under an opened ceiling and the room's .exterior shell go with it."""
    import bpy
    from mathutils import Vector
    removed = []
    fl = R["floor"]; fb = [fl.matrix_world @ Vector(c) for c in fl.bound_box]
    x0, x1 = min(v.x for v in fb) - 0.5, max(v.x for v in fb) + 0.5
    y0, y1 = min(v.y for v in fb) - 0.5, max(v.y for v in fb) + 0.5
    centre = lambda o: sum((o.matrix_world @ Vector(v) for v in o.bound_box), Vector()) / 8
    in_room = lambda cc: x0 <= cc.x <= x1 and y0 <= cc.y <= y1
    fixtures = lambda: [o for o in list(bpy.data.objects) if o.type == "MESH" and o.users_collection
                        and o.users_collection[0].name in ("unique_assets:windows", "unique_assets:doors")]
    ceil_z = None
    for g in chosen:
        if g == "ceiling":
            c = R.get("ceiling")
            if c is not None:
                ceil_z = max((c.matrix_world @ Vector(v)).z for v in c.bound_box)
                removed.append(c.name); _remove(c); R.pop("ceiling")
            continue
        if g == "walls:all":
            w = R.get("wall")
            if w is not None:
                removed.append(w.name); _remove(w); R.pop("wall")
            for o in fixtures():
                if in_room(centre(o)):
                    removed.append(o.name); _remove(o)
            continue
        nq = eval(g.split("n=")[1].split(" d=")[0]); dd = float(g.split("d=")[1])
        n = Vector(nq).normalized()
        k = _cut_faces(R["wall"], lambda c: abs(n.dot(c) - dd) < 0.3)
        removed.append(f"{R['wall'].name}: {k} faces ({g})")
        for o in fixtures():
            cc = centre(o)
            if abs(n.dot(cc) - dd) < 0.5 and in_room(cc):
                removed.append(o.name); _remove(o)
    if ceil_z is not None:
        for o in list(bpy.data.objects):
            if o.type == "MESH" and o.name.startswith("CeilingLightFactory") and "spawn_asset" in o.name and o.users_collection:
                cc = centre(o)
                if in_room(cc) and cc.z > ceil_z - 0.6:
                    removed.append(o.name); _remove(o)
    ex = R.get("exterior")
    if ex is not None:
        removed.append(ex.name); _remove(ex)
    return removed

def measure_sky(cam, n=20, xs=48, ys=27):
    """over n frames x (xs*ys) camera rays: share whose first hit is sky_dome ('sky') and sky_dome or sky_ground
    ('outside' = everything seen through windows / openings).  Returns (sky_mean, outside_mean, outside_per_frame)."""
    import bpy
    sc = bpy.context.scene; fr = cam.data.view_frame(scene=sc)
    f0, f1 = sc.frame_start, sc.frame_end; cur = sc.frame_current; per_s, per_o = [], []
    for f in sorted({int(round(f0 + (f1 - f0) * i / max(n - 1, 1))) for i in range(n)}):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); m = cam.matrix_world; o = m.translation; rot = m.to_3x3(); ks = ko = 0
        for j in range(ys):
            for i in range(xs):
                u, v = (i + 0.5) / xs, (j + 0.5) / ys
                d = (rot @ fr[3].lerp(fr[0], u).lerp(fr[2].lerp(fr[1], u), v)).normalized()
                hit, loc, nn, idx, ob, _ = sc.ray_cast(dg, o, d)
                nm = ob.name if hit else ""
                ks += nm == "sky_dome"; ko += nm in ("sky_dome", "sky_ground")
        per_s.append(ks / (xs * ys)); per_o.append(ko / (xs * ys))
    sc.frame_set(cur)
    return sum(per_s) / len(per_s), sum(per_o) / len(per_o), per_o


def pick_hdri(rng, d=None):
    """(path, stats) of one panorama from <d or SKY_HDRI_DIR>/stats.json, or None"""
    d = d or os.environ.get("SKY_HDRI_DIR", "/n/fs/scratch/sa6924/skysrc/hdri")
    try:
        st = json.load(open(os.path.join(d, "stats.json")))
    except (OSError, ValueError):
        return None
    names = sorted(k for k in st if os.path.isfile(os.path.join(d, k)))
    if not names:
        return None
    n = rng.choice(names)
    return os.path.join(d, n), st[n]


def add_dome_hdri(center, radius, path, st, rng, night=False):
    """same dome mesh; Emission = equirect panorama (Environment Texture on the normalized object-space direction),
    random rotation about z, scaled so the mean of the sky half = target, every channel capped at SKY_HDRI_CAP*target"""
    import bmesh
    import bpy
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=192, v_segments=96, radius=radius)
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("sky_dome"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("sky_dome", me); bpy.context.scene.collection.objects.link(ob); ob.location = center
    for a in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(ob, a):
            setattr(ob, a, False)
    rot_rng = rng.uniform(0, 2 * math.pi)
    if night:
        # night: no brightening -- raw radiance x U(SKY_NIGHT_LO, SKY_NIGHT_HI) (<= 1), floored so the sky mean is never
        # below SKY_NIGHT_FLOOR (never fully black)
        k = rng.uniform(FH._f("SKY_NIGHT_LO", 0.7), FH._f("SKY_NIGHT_HI", 1.0))
        k = max(k, FH._f("SKY_NIGHT_FLOOR", 0.03) / max(st["mean_sky"], 1e-6))
        target = k * st["mean_sky"]
    else:
        lo, hi = FH._f("SKY_HDRI_LO", 0.4), FH._f("SKY_HDRI_HI", 2.5)
        target = math.exp(rng.uniform(math.log(lo), math.log(hi))); k = target / max(st["mean_sky"], 1e-6)
    rot = rot_rng; cap = FH._f("SKY_HDRI_CAP", 20.0) * target
    mat = bpy.data.materials.new("sky_dome_mat"); mat.use_nodes = True; nt = mat.node_tree; N = nt.nodes; L = nt.links
    N.clear()
    tc = N.new("ShaderNodeTexCoord"); nrm = N.new("ShaderNodeVectorMath"); nrm.operation = "NORMALIZE"
    L.new(tc.outputs["Object"], nrm.inputs[0])
    vec = nrm.outputs[0]
    if FH._f("SKY_MIRROR", 0.0) > 0:          # SKY_MIRROR=1: look up (x, y, |z|): below the horizon = sky at the mirrored elevation
        e0 = math.sin(math.radians(FH._f("SKY_MIRROR_MARGIN_DEG", 0.0)))
        sx = N.new("ShaderNodeSeparateXYZ"); L.new(vec, sx.inputs[0]); ab = N.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"
        L.new(sx.outputs["Z"], ab.inputs[0]); cx = N.new("ShaderNodeCombineXYZ")
        # horizon margin: sin(elevation) e = e0 + |z| (1 - e0), so nothing within the margin above the horizon (tree
        # tops, roofs) is sampled; horizontal direction kept, scaled to cos(elevation)
        mt = lambda op: (lambda n: (n.__setattr__("operation", op), n)[1])(N.new("ShaderNodeMath"))
        ez = mt("MULTIPLY"); L.new(ab.outputs[0], ez.inputs[0]); ez.inputs[1].default_value = 1.0 - e0
        ea = mt("ADD"); L.new(ez.outputs[0], ea.inputs[0]); ea.inputs[1].default_value = e0            # e
        e2 = mt("MULTIPLY"); L.new(ea.outputs[0], e2.inputs[0]); L.new(ea.outputs[0], e2.inputs[1])
        c2 = mt("SUBTRACT"); c2.inputs[0].default_value = 1.0; L.new(e2.outputs[0], c2.inputs[1])
        ce = mt("SQRT"); L.new(c2.outputs[0], ce.inputs[0])                                           # cos(elev)
        x2 = mt("MULTIPLY"); L.new(sx.outputs["X"], x2.inputs[0]); L.new(sx.outputs["X"], x2.inputs[1])
        y2 = mt("MULTIPLY"); L.new(sx.outputs["Y"], y2.inputs[0]); L.new(sx.outputs["Y"], y2.inputs[1])
        h2 = mt("ADD"); L.new(x2.outputs[0], h2.inputs[0]); L.new(y2.outputs[0], h2.inputs[1])
        h = mt("SQRT"); L.new(h2.outputs[0], h.inputs[0])
        hm = mt("MAXIMUM"); L.new(h.outputs[0], hm.inputs[0]); hm.inputs[1].default_value = 1e-6
        sc = mt("DIVIDE"); L.new(ce.outputs[0], sc.inputs[0]); L.new(hm.outputs[0], sc.inputs[1])
        xs = mt("MULTIPLY"); L.new(sx.outputs["X"], xs.inputs[0]); L.new(sc.outputs[0], xs.inputs[1])
        ys = mt("MULTIPLY"); L.new(sx.outputs["Y"], ys.inputs[0]); L.new(sc.outputs[0], ys.inputs[1])
        L.new(xs.outputs[0], cx.inputs["X"]); L.new(ys.outputs[0], cx.inputs["Y"]); L.new(ea.outputs[0], cx.inputs["Z"])
        vec = cx.outputs[0]
    mp = N.new("ShaderNodeMapping"); L.new(vec, mp.inputs["Vector"]); mp.inputs["Rotation"].default_value = (0, 0, rot)
    env = N.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(path, check_existing=True); env.interpolation = "Linear"
    L.new(mp.outputs[0], env.inputs["Vector"])
    sp = N.new("ShaderNodeSeparateColor"); L.new(env.outputs["Color"], sp.inputs[0]); cb = N.new("ShaderNodeCombineColor")
    for c in range(3):
        mu = N.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; L.new(sp.outputs[c], mu.inputs[0]); mu.inputs[1].default_value = k
        mn = N.new("ShaderNodeMath"); mn.operation = "MINIMUM"; L.new(mu.outputs[0], mn.inputs[0]); mn.inputs[1].default_value = cap
        L.new(mn.outputs[0], cb.inputs[c])
    em = N.new("ShaderNodeEmission"); L.new(cb.outputs[0], em.inputs["Color"]); em.inputs["Strength"].default_value = 1.0
    out = N.new("ShaderNodeOutputMaterial"); L.new(em.outputs[0], out.inputs["Surface"])
    me.materials.append(mat)
    return dict(hdri=os.path.basename(path), night=night, target_mean=target, scale=k, cap=cap, rotation_z=rot, mirrored=FH._f("SKY_MIRROR", 0.0) > 0, mirror_margin_deg=FH._f("SKY_MIRROR_MARGIN_DEG", 0.0) if FH._f("SKY_MIRROR", 0.0) > 0 else None,
                horizon_rgb=st.get("horizon_rgb"))


def add_ground(center, rng, sky_target, sky=None):
    """SKY_GROUND=1: a 3 km x 3 km static grid mesh 'sky_ground' (96x96 quads) 2 cm below the lowest room-floor top,
    centred on the camera, with one infinigen terrain shader (add_terrain_material).  Inside the house the room floors
    hide it; through the openings it is the near ground, with true parallax in the GT."""
    import bmesh
    import bpy
    from mathutils import Vector
    floors = [o for o in bpy.data.objects if o.type == "MESH" and o.users_collection and o.users_collection[0].name == "unique_assets:room_floor"]
    z = min(max((o.matrix_world @ Vector(c)).z for c in o.bound_box) for o in floors) - 0.02 if floors else 0.0
    # three draws of the removed DTD-image ground (image index among its 5640 images, tile size, brightness), kept
    # so that every later draw from rng -- and so the chosen terrain -- is unchanged
    rng.randrange(5640); rng.uniform(1.5, 4.0); rng.uniform(0.25, 0.6); half = FH._f("SKY_GROUND_HALF", 1500.0)
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=96, y_segments=96, size=half)
    me = bpy.data.meshes.new("sky_ground"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("sky_ground", me); bpy.context.scene.collection.objects.link(ob); ob.location = (center.x, center.y, z)
    for a in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(ob, a):
            setattr(ob, a, False)
    gm = os.environ.get("SKY_GROUND_MAT", "infinigen").strip().lower()
    if gm == "drive":
        # infinigen soil with weight SKY_GROUND_W_SOIL, other infinigen terrain otherwise.  u < SKY_GROUND_W_ASPHALT
        # selected an asphalt photo ground, which was removed: run with SKY_GROUND_W_ASPHALT=0 (final setting).
        wa, ws = FH._f("SKY_GROUND_W_ASPHALT", 0.0), FH._f("SKY_GROUND_W_SOIL", 0.2); u = rng.random()
        if u < wa:
            raise SystemExit("sky_hooks: asphalt ground was removed; set SKY_GROUND_W_ASPHALT=0")
        return dict(add_terrain_material(ob, rng, sky or {}, only="soil" if u < wa + ws else "not_soil"), z=z, half_size_m=half)
    if gm == "infinigen":
        return dict(add_terrain_material(ob, rng, sky or {}), z=z, half_size_m=half)
    raise SystemExit(f"sky_hooks: SKY_GROUND_MAT must be infinigen|drive, got {gm!r}")


TERRAIN = {"soil": "shader_soil", "sand": "shader_SAND", "dirt": "shader_dirt", "mud": "shader_mud", "stone": "shader_stone",
           "chunkyrock": "shader_rocks", "cracked_ground": "shader_cracked_ground", "cobble_stone": "shader_cobblestone"}


def add_terrain_material(ob, rng, sky, only=None):
    """one infinigen terrain SHADER per room (infinigen.assets.materials.terrain, imported
    unchanged; the matching geometry modifier is NOT added, so the plane stays flat), plus mild distance fog: the
    surface is mixed toward an emission of the panorama's horizon colour (x the dome's exposure scale) with factor
    1 - exp(-view_distance / L), L ~ U(500, 1200) m.  The shader's own random draws run under a seeded, restored
    global RNG state, so nothing else in the scene is affected."""
    import importlib
    import random as pyrand
    import numpy as np
    from infinigen.core import surface
    pool = sorted(TERRAIN) if only is None else (["soil"] if only == "soil" else [k for k in sorted(TERRAIN) if k != "soil"])
    name = rng.choice(pool); L_fog = rng.uniform(500.0, 1200.0)
    mod = importlib.import_module(f"infinigen.assets.materials.terrain.{name}")
    st_np, st_py = np.random.get_state(), pyrand.getstate()
    np.random.seed(rng.randrange(2 ** 31)); pyrand.seed(rng.randrange(2 ** 31))
    try:
        surface.add_material(ob, getattr(mod, TERRAIN[name]), input_kwargs={"obj": ob} if name == "sand" else None)
    finally:
        np.random.set_state(st_np); pyrand.setstate(st_py)
    k = sky.get("scale", 1.0); cap = sky.get("cap", 20.0)
    hz = sky.get("horizon_rgb") or [0.6, 0.65, 0.7]
    fogc = [min(cap, c * k) for c in hz]
    for slot in ob.material_slots:
        m = slot.material
        if m is None or not m.use_nodes:
            continue
        N, Lk = m.node_tree.nodes, m.node_tree.links
        out = next((n for n in N if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output), None) or \
            next((n for n in N if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        if out is None or not out.inputs["Surface"].is_linked:
            continue
        src = out.inputs["Surface"].links[0].from_socket
        cam = N.new("ShaderNodeCameraData")
        dv = N.new("ShaderNodeMath"); dv.operation = "DIVIDE"; Lk.new(cam.outputs["View Distance"], dv.inputs[0]); dv.inputs[1].default_value = -L_fog
        ex = N.new("ShaderNodeMath"); ex.operation = "EXPONENT"; Lk.new(dv.outputs[0], ex.inputs[0])
        fo = N.new("ShaderNodeMath"); fo.operation = "SUBTRACT"; fo.inputs[0].default_value = 1.0; Lk.new(ex.outputs[0], fo.inputs[1])
        em = N.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (*fogc, 1.0); em.inputs["Strength"].default_value = 1.0
        mx = N.new("ShaderNodeMixShader"); Lk.new(fo.outputs[0], mx.inputs["Fac"]); Lk.new(src, mx.inputs[1]); Lk.new(em.outputs[0], mx.inputs[2])
        Lk.new(mx.outputs[0], out.inputs["Surface"])
    return dict(material="infinigen:" + name, fog_L_m=L_fog, fog_rgb=fogc)


def apply_sky(cam_rigs):
    from mathutils import Vector
    seed = FH._scene_seed()
    info = dict(seed=seed, radius=FH._f("SKY_R", 2000.0))
    info.update(delete_glass())
    cam = cam_rigs[0].children[0]
    mats = _cam_frames(cam)
    center = sum((m.translation for m in mats), Vector()) / len(mats)
    info["mode"] = os.environ.get("SKY_MODE", "hdri").strip().lower()
    night = info["mode"] == "hdri" and bool(os.environ.get("SKY_HDRI_NIGHT_DIR")) and FH._rng("sky_night").random() < FH._f("SKY_NIGHT_P", 0.05)
    if info["mode"] != "hdri":
        raise SystemExit(f"sky_hooks: SKY_MODE must be hdri, got {info['mode']!r}")
    h = pick_hdri(FH._rng("sky_hdri"), os.environ["SKY_HDRI_NIGHT_DIR"]) if night else pick_hdri(FH._rng("sky_hdri"))
    if h is None:
        raise SystemExit("sky_hooks: no HDRI found (SKY_HDRI_DIR / SKY_HDRI_NIGHT_DIR with stats.json)")
    info["sky_params"] = add_dome_hdri(center, info["radius"], h[0], h[1], FH._rng("sky_hdri_params"), night=night)
    info["dome_center"] = list(center)
    if FH._f("SKY_GROUND", 0.0) > 0:
        tgt = info["sky_params"]["target_mean"]
        info["ground"] = add_ground(center, FH._rng("sky_ground"), tgt, info["sky_params"])
    info["sky_share_before_opening"], info["outside_share_before_opening"], _ = measure_sky(cam)
    info["open"] = FH._rng("sky_open").random() < FH._f("SKY_OPEN_P", 1.0)
    if info["open"]:
        # planned on the OUTSIDE share (dome + ground), so the same walls open with or without a ground plane
        plan, R = plan_opening(cam, FH._f("SKY_TARGET", 0.20), int(FH._f("SKY_MAXOPEN", 2)), base_share=info["outside_share_before_opening"])
        force = os.environ.get("SKY_FORCE", "").strip().lower()
        if force == "all" and R is not None:
            # SKY_FORCE=all: the camera room's ceiling and ALL its walls
            plan["planner_choice"] = plan["chosen"]; plan["chosen"] = ["ceiling", "walls:all"]
            plan["predicted_sky"] = info["outside_share_before_opening"] + sum(st_["eff"] for g_, st_ in plan["planes"].items() if g_ == "ceiling" or g_.startswith("wall n="))
        elif force == "ceiling+wall" and R is not None and "ceiling" in R:
            # SKY_FORCE=ceiling+wall: the ceiling AND the camera room's wall plane with the highest coverage*clear
            # (the most-seen wall that faces outside; if none is clear, the most-seen wall).
            plan["planner_choice"] = plan["chosen"]; ch = ["ceiling"]
            walls = [g for g in plan["planes"] if g.startswith("wall n=")]
            if walls:
                ch.append(max(walls, key=lambda g: (plan["planes"][g]["eff"], plan["planes"][g]["coverage"])))
            plan["chosen"] = ch
            plan["predicted_sky"] = info["outside_share_before_opening"] + sum(plan["planes"].get(g, {}).get("eff", 0.0) for g in ch)
        info["plan"] = plan
        if R is not None:
            info["removed"] = apply_opening(R, plan["chosen"])
    info["sky_share"], info["outside_share"], info["outside_share_per_frame"] = measure_sky(cam)
    info["ground_share"] = info["outside_share"] - info["sky_share"]          # rays whose first hit is sky_ground
    info["hidden_or_deleted"] = info.get("removed", []); info["hide_mode"] = "deleted"
    logger.warning("sky_hooks: mode=%s ground=%s seed=%s open=%s chosen=%s before=%.3f predicted=%.3f outside=%.3f sky=%.3f glass_faces=%d",
                   info["mode"], "ground" in info, seed, info["open"], info.get("plan", {}).get("chosen"), info["outside_share_before_opening"],
                   info.get("plan", {}).get("predicted_sky", 0.0), info["outside_share"], info["sky_share"], info["glass_faces_deleted"])
    of = _out_folder()
    if of:
        try:
            json.dump(info, open(os.path.join(of, "sky_info.json"), "w"), indent=1, default=str)
        except OSError as e:
            logger.warning("sky_hooks: could not write sky_info.json: %s", e)
    return info


def install():
    import infinigen.core.execute_tasks as ET
    if getattr(ET.animate, "_sky", False):
        return
    orig = ET.animate

    def wrapped(cam_rigs, *a, **kw):
        out = orig(cam_rigs, *a, **kw)
        apply_sky(cam_rigs)
        return out

    wrapped._sky = True
    ET.animate = wrapped
    logger.warning("sky_hooks: installed (SKY_OPEN_P=%s SKY_R=%s)", os.environ.get("SKY_OPEN_P", "1.0"), os.environ.get("SKY_R", "2000"))
