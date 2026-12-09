"""Textures for the DancingThings renders: surface selection (spx_hooks), SimpleProc bump (spxfull_hooks) and the
SPX-v2 builder (spxv2_hooks), merged into one module.

== surface selection (spx_hooks)
SPX: procedural materials on movers and room surfaces.

This module selects the surfaces and owns the animate() wrapper; the material itself is built by
_apply_proc_material(obj, scale, rot_z, r), which spxv2_hooks.install() binds to its SPX-v2 builder.

  - wraps ET.animate and applies AFTER it (animate() runs
    retarget_materials_on_objects_to_uv with a scene-wide planar UV; anything
    applied before is rewired onto it and renders as flat average colour)
  - mover set   = union(_is_dynamic, is_candidate), deduped by name
  - wall set    = FB_TEX_SURFACES suffix match, probability FB_TEX_WALL_P
  - per-datablock dedup via done_data (obj.data.materials.clear() edits the MESH,
    so instances sharing a mesh would otherwise all take the last material)
  - scale       = log-uniform FB_TEX_SCALE_LO..HI repeats/m (walls: WALL_SCALE_*)
                  multiplied by obj.dimensions
  - rotation    = uniform 0..2pi about Z

WHY IT DOES NOT SWIM
  After animate() the UV is a scene-wide planar bake, so materials use
  TexCoord.Generated -> Mapping -> tex.Vector.  Generated/orco is baked from the
  REST mesh, so the pattern is welded to the surface as spd_deform moves it.

== SimpleProc bump (spxfull_hooks)
SimpleProc's bump shader (SimpleProc/datagen/add_displacement_shader.py), added on top of every SPX-v2 material
by spxv2_hooks._builder_v2.

Copied from add_displacement_shader.py with its defaults (use_bump=1, min/max_detail=10, scale=0.02, freq=30):
    Noise(Detail=10, Scale=30)(coords).Fac - 0.5  -> * Geometry.Normal -> * amp
    -> VectorMath ADD -> Material Output.Displacement
    amp = 0 with prob 0.2, else exp-uniform(0.1, 1) * 0.02
Two deliberate deviations, both required for moving / deforming objects:
  1. coords.  SimpleProc feeds Geometry.Position (WORLD space; fine in its static scenes).
     On anything that moves that pattern would slide over the surface.  Here:
     TexCoord.Generated (orco = rest mesh, the same anchor as the SPX colour) times obj.dimensions,
     so Scale=30 still means ~30 noise cycles per metre, as in SimpleProc.
  2. displacement_method = 'BUMP' (SimpleProc: 'BOTH').  The flow labels come from the
     savemesh geometry; true displacement would move the rendered surface off that
     geometry.  Bump changes shading only.
amp uses its OWN RNG (crc32 of the object name), never the material RNG `r`.

== SPX-v2 builder (spxv2_hooks)
SPX-v2 materials (SimpleProc v2b).

Why: the KITTI grayscale diagnostic showed SPX models lose 0.5-1.5 EPE to KITTI's colour statistics while DTD models do
not; SPX surfaces are two saturated tones with the fine detail in chroma (chroma/luma 1.1 vs DTD 0.6).
So v2 puts its detail in LUMINANCE and draws desaturated multi-tone palettes.

Every material is built by spx_hooks._apply_proc_material(obj, scale, rot_z, r) (called from spx_hooks._apply_proc_textures,
which does the object selection, RNG, scale and rotation draws).  install() binds that name to _material below.

Builder:
  pattern  kind = pure (7.5%) | noise | wave | brick; TexCoord.Generated -> Mapping(scale * dims, rot_z)
           -> texture (Scale U(1,5)).
  palette  K = 3..5 tones; hue h0 +- 0.08 (one material family), saturation U(SPXV2_SAT_MIN, SPXV2_SAT_MAX), HSV value spread over
           0.15..0.90 (even spacing + jitter) so neighbouring regions differ in BRIGHTNESS, not only in hue.
           noise/wave: continuous Fac -> ColorRamp(CONSTANT) with K-1 sharp steps (noise Fac lives in ~0.31-0.63, so its steps
           are drawn there; wave in 0.15-0.85).  brick: Color1 / Color2 / Mortar = three palette tones.  pure: one tone.
  bump     Bump(Height = RGBToBW(pattern colour), Strength SPXV2_BUMP=0.5, Distance SPXV2_BUMP_DIST=0.003 m) -> BSDF Normal:
           edges between tones get real shading (the "pattern-derived bump").  Roughness R0 + 0.15 * (luma - 0.5) per region.
           Plus SimpleProc's bump shader (spxfull_hooks._add_bump).
  BSDF     Metallic 0, Specular U(0.2,0.5), Roughness U(0.5,0.9), Alpha 1, no transmission, opaque.
Luminance layers (each multiplies RGB by ONE scalar, so chroma is untouched):
  second   sharp noise/brick mask at min(base frequency * U(5,10), SPXV2_FINE_FMAX=60) cycles/m, factor 1 - c * mask,
  layer    c ~ U(SPXV2_FINE_C_LO, SPXV2_FINE_C_HI).  The 60 cycles/m cap is the pixel-footprint limit: 15 mm lens, 1280 px -> ~4 mm/px
           at 3 m; finer detail is averaged by antialiasing into colour clouds.
  shading  noise at U(0.5, 2) cycles/m, factor 1 + 2 * SPXV2_SHADE(0.10) * (Fac - 0.5) / 0.5, clamped  (+-10% slow gradient)
  grain    noise at U(SPXV2_GRAIN_LO=20, SPXV2_GRAIN_HI=60) cycles/m, Detail 2, factor 1 + SPXV2_GRAIN(0.04) * (Fac - 0.5) / 0.072
           (Blender noise Fac std ~0.072) -> grain std ~= SPXV2_GRAIN of the base brightness
  All coordinates are TexCoord.Generated (orco, rest mesh) times obj.dimensions -> metres, welded to deforming surfaces.
All draws for the new layers use their own RNG (seeded from the object name) so the base pattern draws use `r` exactly once each.
v2b = SPXV2_SAT_MIN=0.40 SPXV2_SAT_MAX=0.90 SPXV2_FINE_C_LO=0.10 SPXV2_FINE_C_HI=0.20 (the defaults below; the values used for the released renders).
"""
import colorsys
import logging
import math
import os
import random
import zlib

import bpy

from . import hooks_common as FB

logger = logging.getLogger(__name__)


# ============================================================== SimpleProc bump (spxfull_hooks)
# Adapted from SimpleProc (https://github.com/princeton-vl/SimpleProc, datagen/add_displacement_shader.py)
# by Zeyu Ma.  Copyright (c) 2026, Princeton Vision & Learning Lab.  BSD 3-Clause License; see the LICENSE file
# in the root directory of this source tree.  The SPX-v2 builder below follows SimpleProc's pattern recipe
# (pure / noise / wave / brick, datagen/add_material.py).

FREQ, DETAIL, AMP_SCALE, P_ZERO = 30.0, 10.0, 0.02, 0.2


def _exp_uniform(lo, hi, r):
    return math.exp(math.log(hi / lo) * r.random() + math.log(lo))


def _add_bump(obj, mat):
    r = random.Random(zlib.crc32(f"spxfull:{obj.name}".encode()))
    amp = 0.0 if r.random() < P_ZERO else _exp_uniform(0.1, 1.0, r) * AMP_SCALE
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")

    coord = nodes.new("ShaderNodeTexCoord")
    mapn = nodes.new("ShaderNodeMapping")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (max(d.x, 1e-3), max(d.y, 1e-3), max(d.z, 1e-3))
    links.new(coord.outputs["Generated"], mapn.inputs["Vector"])

    tex = nodes.new("ShaderNodeTexNoise")
    tex.inputs["Detail"].default_value = DETAIL
    tex.inputs["Scale"].default_value = FREQ
    links.new(mapn.outputs["Vector"], tex.inputs["Vector"])

    sub = nodes.new("ShaderNodeMath"); sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    links.new(tex.outputs["Fac"], sub.inputs[0])

    geo = nodes.new("ShaderNodeNewGeometry")
    s1 = nodes.new("ShaderNodeVectorMath"); s1.operation = "SCALE"
    links.new(geo.outputs["Normal"], s1.inputs[0]); links.new(sub.outputs["Value"], s1.inputs[3])
    s2 = nodes.new("ShaderNodeVectorMath"); s2.operation = "SCALE"
    s2.inputs[3].default_value = amp
    links.new(s1.outputs["Vector"], s2.inputs[0])
    add = nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"
    links.new(s2.outputs["Vector"], add.inputs[1])
    links.new(add.outputs["Vector"], out.inputs["Displacement"])
    try:
        mat.displacement_method = "BUMP"
    except (AttributeError, TypeError):
        mat.cycles.displacement_method = "BUMP"
    return amp


# ============================================================== surface selection (spx_hooks)
_rng = FB._rng
_env = FB._env
_A = FB._A
_is_dynamic = FB._is_dynamic

_apply_proc_material = None   # bound by spxv2_hooks.install()


def _apply_proc_textures():
    A = _A()
    try:
        A.as_is_seen()
    except Exception:
        logger.exception("spx_hooks: as_is_seen failed; object list may be off")

    dyn = [o for o in bpy.data.objects if _is_dynamic(o)]
    cand = [o for o in bpy.data.objects if A.is_candidate(o)]
    seen_names = set()
    movers = []
    for o in dyn + cand:
        if o.name not in seen_names:
            seen_names.add(o.name)
            movers.append(o)
    how = f"union: {len(dyn)} animated + {len(cand)} unanimated candidates"

    _sfx = tuple("." + x.strip() for x in
                 _env("FB_TEX_SURFACES", "wall,floor,ceiling").split(",") if x.strip())
    walls = [o for o in bpy.data.objects
             if o.type == "MESH" and any(o.name.endswith(x) or x in o.name for x in _sfx)]

    kinds = []
    n_mov = n_wall = n_shared = 0
    done_data = set()

    for o in movers:
        if o.data.name in done_data:
            n_shared += 1
            continue
        done_data.add(o.data.name)
        r = _rng("tex|" + o.name)
        sc = math.exp(r.uniform(math.log(FB._f("FB_TEX_SCALE_LO", 3.0)),
                                math.log(FB._f("FB_TEX_SCALE_HI", 15.0))))
        try:
            kinds.append(_apply_proc_material(o, sc, r.uniform(0, 2 * math.pi), r))
            n_mov += 1
        except Exception:
            logger.exception("spx_hooks: failed on %s", o.name)

    for o in walls:
        rr = _rng("texwall|" + o.name)
        if rr.random() >= FB._f("FB_TEX_WALL_P", 1.0):
            continue
        if o.data.name in done_data:
            n_shared += 1
            continue
        done_data.add(o.data.name)
        sc = math.exp(rr.uniform(math.log(FB._f("FB_TEX_WALL_SCALE_LO", 1.0)),
                                 math.log(FB._f("FB_TEX_WALL_SCALE_HI", 4.0))))
        try:
            kinds.append(_apply_proc_material(o, sc, rr.uniform(0, 2 * math.pi), rr))
            n_wall += 1
        except Exception:
            logger.exception("spx_hooks: failed on wall %s", o.name)

    from collections import Counter
    logger.warning("spx_hooks SPX: room surfaces matched %s -> %d objects, %d textured",
                   ",".join(_sfx), len(walls), n_wall)
    logger.warning("spx_hooks SPX: mover selection via %s", how)
    logger.warning("spx_hooks SPX: %d/%d movers, %d/%d walls textured (%d shared a mesh)",
                   n_mov, len(movers), n_wall, len(walls), n_shared)
    logger.warning("spx_hooks SPX: procedural kinds used: %s", dict(Counter(kinds)))


def install_spx_tex():
    """Procedural material on every mover, and on FB_TEX_WALL_P of walls."""
    import infinigen.core.execute_tasks as ET

    if getattr(ET.animate, "_spx_tex", False):
        return
    orig = ET.animate

    def wrapped(cam_rigs, *a, **kw):
        out = orig(cam_rigs, *a, **kw)
        try:
            _apply_proc_textures()
        except Exception:
            logger.exception("spx_hooks SPX: failed; scene renders with stock materials")
        return out

    wrapped._spx_tex = True
    ET.animate = wrapped
    logger.warning(
        "spx_hooks: SPX on  movers 100%% | walls %d%% | scale log-uniform %.1f-%.1f repeats/m "
        "(walls %.2f-%.2f) | coords=GENERATED (no swim)",
        int(100 * FB._f("FB_TEX_WALL_P", 1.0)), FB._f("FB_TEX_SCALE_LO", 3.0), FB._f("FB_TEX_SCALE_HI", 15.0),
        FB._f("FB_TEX_WALL_SCALE_LO", 1.0), FB._f("FB_TEX_WALL_SCALE_HI", 4.0))


# ============================================================== SPX-v2 builder (spxv2_hooks)
_stats = {"total": 0}


def _f(k, d):
    return float(os.environ.get(k, d))


P_PURE = 0.075


def _rng2(obj, tag):
    return random.Random(zlib.crc32(f"spxv2:{tag}:{obj.name}".encode()))


def _palette(r, k):
    h0 = r.random(); smax = _f("SPXV2_SAT_MAX", 0.90)
    vals = [0.15 + (0.75 * i / (k - 1)) + r.uniform(-0.04, 0.04) for i in range(k)]
    cols = []
    for v in vals:
        h = (h0 + r.uniform(-0.08, 0.08)) % 1.0
        cols.append(colorsys.hsv_to_rgb(h, r.uniform(_f("SPXV2_SAT_MIN", 0.40), smax), min(max(v, 0.05), 0.95)))
    r.shuffle(cols)
    return cols


def _metres(nt, obj):
    coord = nt.nodes.new("ShaderNodeTexCoord"); mapn = nt.nodes.new("ShaderNodeMapping")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (max(d.x, 1e-3), max(d.y, 1e-3), max(d.z, 1e-3))
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])
    return mapn.outputs["Vector"]


def _math(nt, op, a=None, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs["Value"]


def _noise(nt, vec, scale, detail=2.0):
    t = nt.nodes.new("ShaderNodeTexNoise")
    t.inputs["Scale"].default_value = scale; t.inputs["Detail"].default_value = detail
    nt.links.new(vec, t.inputs["Vector"])
    return t.outputs["Fac"]


def _lum_factor(nt, obj, base_freq, rr):
    """Scalar brightness factor (socket) from the second layer, shading and grain."""
    m = _metres(nt, obj)
    # second layer
    f = min(base_freq * rr.uniform(5, 10), _f("SPXV2_FINE_FMAX", 60.0))
    c = rr.uniform(_f("SPXV2_FINE_C_LO", 0.10), _f("SPXV2_FINE_C_HI", 0.20))
    if rr.random() < 0.5:
        mask = _math(nt, "GREATER_THAN", _noise(nt, m, f, 1.0), 0.5)
    else:
        b = nt.nodes.new("ShaderNodeTexBrick"); b.inputs["Scale"].default_value = f
        b.inputs["Color1"].default_value = (1, 1, 1, 1); b.inputs["Color2"].default_value = (1, 1, 1, 1)
        nt.links.new(m, b.inputs["Vector"]); mask = b.outputs["Fac"]
    fac = _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", mask, c))
    _stats["fine"] = _stats.get("fine", 0) + 1
    # shading
    sh = _f("SPXV2_SHADE", 0.10)
    s = _math(nt, "ADD", 1.0, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", _noise(nt, m, rr.uniform(0.5, 2.0), 1.0), 0.5), 2 * sh / 0.5))
    s = _math(nt, "MAXIMUM", _math(nt, "MINIMUM", s, 1 + sh), 1 - sh)
    fac = _math(nt, "MULTIPLY", fac, s)
    # grain
    g = _f("SPXV2_GRAIN", 0.04)
    gn = _noise(nt, m, rr.uniform(_f("SPXV2_GRAIN_LO", 20.0), _f("SPXV2_GRAIN_HI", 60.0)), 2.0)
    fac = _math(nt, "MULTIPLY", fac, _math(nt, "ADD", 1.0, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", gn, 0.5), g / 0.072)))
    return fac


def _apply_lum(nt, color_sock, fac):
    """Base Color = color * fac (VectorMath SCALE: one scalar on all channels -> chroma unchanged)."""
    s = nt.nodes.new("ShaderNodeVectorMath"); s.operation = "SCALE"
    nt.links.new(color_sock, s.inputs[0]); nt.links.new(fac, s.inputs[3])
    return s.outputs["Vector"]


def _builder_v2(obj, scale, rot_z, r):
    import bpy
    mat = bpy.data.materials.new(f"spxv2_{obj.name[:40]}"); mat.use_nodes = True; nt = mat.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    mapn = nt.nodes.new("ShaderNodeMapping"); coord = nt.nodes.new("ShaderNodeTexCoord")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (scale * max(d.x, 1e-3), scale * max(d.y, 1e-3), scale * max(d.z, 1e-3))
    mapn.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])

    u = r.random()
    kinds = ["noise", "wave", "brick"]
    kind = "pure" if u < P_PURE else kinds[min(int((u - P_PURE) / (1 - P_PURE) * len(kinds)), len(kinds) - 1)]
    k = 3 if kind == "brick" else r.randint(3, 5)
    pal = _palette(r, k); tex_s = r.uniform(1, 5)
    if kind in ("noise", "wave"):
        if kind == "noise":
            tex = nt.nodes.new("ShaderNodeTexNoise"); lo, hi = 0.36, 0.60
        else:
            tex = nt.nodes.new("ShaderNodeTexWave"); lo, hi = 0.15, 0.85
            tex.inputs["Distortion"].default_value = r.uniform(0, 10)
            tex.bands_direction = "X" if r.random() < 0.5 else "Y"
        tex.inputs["Scale"].default_value = tex_s
        nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB"); cr = ramp.color_ramp; cr.interpolation = "CONSTANT"
        steps = sorted(r.uniform(lo, hi) for _ in range(k - 1))
        cr.elements[0].position = 0.0; cr.elements[0].color = (*pal[0], 1)
        cr.elements[1].position = steps[0]; cr.elements[1].color = (*pal[1], 1)
        for i in range(2, k):
            e = cr.elements.new(steps[i - 1]); e.color = (*pal[i], 1)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"]); col = ramp.outputs["Color"]
    elif kind == "brick":
        tex = nt.nodes.new("ShaderNodeTexBrick"); tex.inputs["Scale"].default_value = tex_s
        tex.inputs["Color1"].default_value = (*pal[0], 1); tex.inputs["Color2"].default_value = (*pal[1], 1)
        tex.inputs["Mortar"].default_value = (*pal[2], 1)
        nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"]); col = tex.outputs["Color"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs["Color"].default_value = (*pal[0], 1); col = rgb.outputs["Color"]

    rr = _rng2(obj, "layers")
    bw = nt.nodes.new("ShaderNodeRGBToBW"); nt.links.new(col, bw.inputs["Color"])
    nt.links.new(_apply_lum(nt, col, _lum_factor(nt, obj, scale * tex_s, rr)), bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = _f("SPXV2_BUMP", 0.5); bump.inputs["Distance"].default_value = _f("SPXV2_BUMP_DIST", 0.003)
    nt.links.new(bw.outputs["Val"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    def setin(name, v):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = v
    r0 = r.uniform(0.5, 0.9)
    nt.links.new(_math(nt, "MAXIMUM", _math(nt, "MINIMUM", _math(nt, "ADD", r0, _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", bw.outputs["Val"], 0.5), 0.15)), 1.0), 0.05),
                 bsdf.inputs["Roughness"])
    setin("Metallic", 0.0); setin("Specular", r.uniform(0.2, 0.5)); setin("Specular IOR Level", r.uniform(0.2, 0.5))
    setin("Alpha", 1.0); setin("Transmission", 0.0); setin("Transmission Weight", 0.0); setin("Emission Strength", 0.0)
    try:
        mat.blend_method = "OPAQUE"
    except (AttributeError, TypeError):
        pass
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.clear(); obj.data.materials.append(mat)
    _add_bump(obj, mat)                    # SimpleProc bump shader
    return f"v2:{kind}:k{k}"


def _material(obj, scale, rot_z, r):
    _stats["total"] += 1
    k = _builder_v2(obj, scale, rot_z, r)
    kk = k.split(":")[1]
    _stats[kk] = _stats.get(kk, 0) + 1
    return k


_orig_textures = _apply_proc_textures


def _textures(*a, **kw):
    for key in list(_stats):
        _stats[key] = 0
    res = _orig_textures(*a, **kw)
    logger.warning("spxv2_hooks: %s", dict(_stats))
    return res


def install():
    global _apply_proc_material, _apply_proc_textures
    _apply_proc_material = _material
    _apply_proc_textures = _textures
    logger.warning("spxv2_hooks: installed (grain %.3f @ %g-%g c/m, shade %.2f, fine contrast %.2f-%.2f cap %g c/m, "
                   "bump %.2f/%.4f m, sat %.2f-%.2f)",
                   _f("SPXV2_GRAIN", 0.04), _f("SPXV2_GRAIN_LO", 20), _f("SPXV2_GRAIN_HI", 60), _f("SPXV2_SHADE", 0.1),
                   _f("SPXV2_FINE_C_LO", 0.10), _f("SPXV2_FINE_C_HI", 0.20), _f("SPXV2_FINE_FMAX", 60),
                   _f("SPXV2_BUMP", 0.5), _f("SPXV2_BUMP_DIST", 0.003), _f("SPXV2_SAT_MIN", 0.40), _f("SPXV2_SAT_MAX", 0.90))
