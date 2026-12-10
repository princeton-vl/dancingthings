# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors:
# - Stamatis Alexandropoulos:

# Parts of this file derive from SimpleProc (https://github.com/princeton-vl/SimpleProc),
# Copyright (c) 2026, Princeton Vision & Learning Lab, BSD 3-Clause License:
# - _add_bump is a PORT of SimpleProc/datagen/add_displacement_shader.py: the same shader node graph and constants
#   (use_bump=1, min/max_detail=10, scale=0.02, freq=30, amplitude 0 with probability 0.2 else exp-uniform(0.1, 1)
#   * scale) rewritten in this file's style with its own per-object seeding, and two modifications: the noise is
#   sampled in rest-mesh Generated coordinates instead of world Position, and the result is used as bump only
#   (displacement_method = 'BUMP') instead of true displacement.
# - _builder_v2 follows the material recipe of SimpleProc/datagen/add_material.py (seeded palette, pattern mixes,
#   pattern-derived bump) but is new code.


"""SimpleProc-style procedural textures for the DancingThings renders.

 SimpleProc material (https://github.com/princeton-vl/SimpleProc, datagen/add_material.py and
add_displacement_shader.py): a seeded base pattern (pure, noise, wave or brick) coloured from a random
palette, a bump derived from the pattern, a principled BSDF, and a noise displacement shader sampled in
world position with true displacement.

What changed in the SimpleProc-style procedural textures, for moving and deforming objects:
  - all texture coordinates are TexCoord.Generated (rest mesh) times obj.dimensions, so the pattern is
    welded to the surface instead of sliding through it;
  - the displacement shader is bump only, so the rendered surface stays on the geometry the flow
    labels come from;
  - the palette is 3-5 desaturated tones of one hue spread in brightness, and the fine detail, shading
    and grain layers scale luminance only, so the detail is in brightness rather than colour.
"""

import colorsys
import logging
import math
import random
import zlib

import bpy
import gin

from infinigen.core import init

logger = logging.getLogger(__name__)


# ============================================================== SimpleProc bump (_add_bump)
# Adapted from SimpleProc (https://github.com/princeton-vl/SimpleProc, datagen/add_displacement_shader.py)
# by Zeyu Ma.  Copyright (c) 2026, Princeton Vision & Learning Lab.  BSD 3-Clause License; see the LICENSE file
# in the root directory of this source tree.  The v2 builder below follows SimpleProc's pattern recipe
# (pure / noise / wave / brick, datagen/add_material.py).

FREQ, DETAIL, AMP_SCALE, P_ZERO = 30.0, 10.0, 0.02, 0.2


def _exp_uniform(lo, hi, r):
    """Log-uniform draw in [lo, hi] from random.Random r."""
    return math.exp(math.log(hi / lo) * r.random() + math.log(lo))


def _add_bump(obj, mat):
    """SimpleProc bump: a seeded noise-driven displacement, used as bump only, in rest-mesh (Generated) coordinates."""
    r = random.Random(zlib.crc32(f"spxfull:{obj.name}".encode()))
    amp = 0.0 if r.random() < P_ZERO else _exp_uniform(0.1, 1.0, r) * AMP_SCALE
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    out = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")

    coord = nodes.new("ShaderNodeTexCoord")
    mapn = nodes.new("ShaderNodeMapping")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (
        max(d.x, 1e-3),
        max(d.y, 1e-3),
        max(d.z, 1e-3),
    )
    links.new(coord.outputs["Generated"], mapn.inputs["Vector"])

    tex = nodes.new("ShaderNodeTexNoise")
    tex.inputs["Detail"].default_value = DETAIL
    tex.inputs["Scale"].default_value = FREQ
    links.new(mapn.outputs["Vector"], tex.inputs["Vector"])

    sub = nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    links.new(tex.outputs["Fac"], sub.inputs[0])

    geo = nodes.new("ShaderNodeNewGeometry")
    s1 = nodes.new("ShaderNodeVectorMath")
    s1.operation = "SCALE"
    links.new(geo.outputs["Normal"], s1.inputs[0])
    links.new(sub.outputs["Value"], s1.inputs[3])
    s2 = nodes.new("ShaderNodeVectorMath")
    s2.operation = "SCALE"
    s2.inputs[3].default_value = amp
    links.new(s1.outputs["Vector"], s2.inputs[0])
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    links.new(s2.outputs["Vector"], add.inputs[1])
    links.new(add.outputs["Vector"], out.inputs["Displacement"])
    try:
        mat.displacement_method = "BUMP"
    except (AttributeError, TypeError):
        mat.cycles.displacement_method = "BUMP"
    return amp


def _is_dynamic(obj):
    """True for a mesh with an animation action or animated shape keys (a DancingThings mover)."""
    if obj.type != "MESH":
        return False
    if obj.animation_data is not None and obj.animation_data.action is not None:
        return True
    sk = getattr(obj.data, "shape_keys", None)
    return sk is not None and sk.animation_data is not None


@gin.configurable("simpleproc_style_textures")
def apply(
    surfaces=("wall", "floor", "ceiling"),
    wall_p=1.0,
    scale=(3.0, 15.0),
    wall_scale=(1.0, 4.0),
):
    """Procedural v2 material on every mover, and on wall_p of the room surfaces named in `surfaces`."""
    from infinigen_examples import animate_scene as A

    for key in list(_stats):
        _stats[key] = 0
    logger.warning(
        "textures: SimpleProc-style on  movers 100%% | walls %d%% | scale log-uniform %.1f-%.1f repeats/m "
        "(walls %.2f-%.2f) | coords=GENERATED (no swim)",
        int(100 * wall_p),
        scale[0],
        scale[1],
        wall_scale[0],
        wall_scale[1],
    )
    try:
        _apply_proc_textures(A, surfaces, wall_p, scale, wall_scale)
    except Exception:
        logger.exception("textures: failed; scene renders with stock materials")
    logger.warning("textures: %s", dict(_stats))


def _apply_proc_textures(A, surfaces, wall_p, scale, wall_scale):
    """Give every mover and the chosen room surfaces a seeded procedural material; fills _stats."""
    try:
        A.as_is_seen()
    except Exception:
        logger.exception("textures: as_is_seen failed; object list may be off")

    dyn = [o for o in bpy.data.objects if _is_dynamic(o)]
    cand = [o for o in bpy.data.objects if A.is_candidate(o)]
    seen_names = set()
    movers = []
    for o in dyn + cand:
        if o.name not in seen_names:
            seen_names.add(o.name)
            movers.append(o)
    how = f"union: {len(dyn)} animated + {len(cand)} unanimated candidates"

    _sfx = tuple("." + x.strip() for x in surfaces if x.strip())
    walls = [
        o
        for o in bpy.data.objects
        if o.type == "MESH" and any(o.name.endswith(x) or x in o.name for x in _sfx)
    ]

    kinds = []
    n_mov = n_wall = n_shared = 0
    done_data = set()

    for o in movers:
        if o.data.name in done_data:
            n_shared += 1
            continue
        done_data.add(o.data.name)
        r = init.scene_rng("tex|" + o.name)
        sc = math.exp(r.uniform(math.log(float(scale[0])), math.log(float(scale[1]))))
        try:
            kinds.append(_material(o, sc, r.uniform(0, 2 * math.pi), r))
            n_mov += 1
        except Exception:
            logger.exception("textures: failed on %s", o.name)

    for o in walls:
        rr = init.scene_rng("texwall|" + o.name)
        if rr.random() >= float(wall_p):
            continue
        if o.data.name in done_data:
            n_shared += 1
            continue
        done_data.add(o.data.name)
        sc = math.exp(
            rr.uniform(math.log(float(wall_scale[0])), math.log(float(wall_scale[1])))
        )
        try:
            kinds.append(_material(o, sc, rr.uniform(0, 2 * math.pi), rr))
            n_wall += 1
        except Exception:
            logger.exception("textures: failed on wall %s", o.name)

    from collections import Counter

    logger.warning(
        "textures: room surfaces matched %s -> %d objects, %d textured",
        ",".join(_sfx),
        len(walls),
        n_wall,
    )
    logger.warning("textures: mover selection via %s", how)
    logger.warning(
        "textures: %d/%d movers, %d/%d walls textured (%d shared a mesh)",
        n_mov,
        len(movers),
        n_wall,
        len(walls),
        n_shared,
    )
    logger.warning("textures: procedural kinds used: %s", dict(Counter(kinds)))


_stats = {"total": 0}


@gin.configurable("simpleproc_style_textures_v2")
def _params(
    sat=(0.40, 0.90),
    fine_c=(0.10, 0.20),
    fine_fmax=60.0,
    shade=0.10,
    grain=0.04,
    grain_freq=(20.0, 60.0),
    bump=0.5,
    bump_dist=0.003,
):
    """v2 builder constants (v2b defaults = the released renders)."""
    return dict(
        sat_min=float(sat[0]),
        sat_max=float(sat[1]),
        fine_c_lo=float(fine_c[0]),
        fine_c_hi=float(fine_c[1]),
        fine_fmax=float(fine_fmax),
        shade=float(shade),
        grain=float(grain),
        grain_lo=float(grain_freq[0]),
        grain_hi=float(grain_freq[1]),
        bump=float(bump),
        bump_dist=float(bump_dist),
    )


P_PURE = 0.075


def _rng2(obj, tag):
    return random.Random(zlib.crc32(f"spxv2:{tag}:{obj.name}".encode()))


def _palette(r, k):
    P = _params()
    h0 = r.random()
    smax = P["sat_max"]
    vals = [0.15 + (0.75 * i / (k - 1)) + r.uniform(-0.04, 0.04) for i in range(k)]
    cols = []
    for v in vals:
        h = (h0 + r.uniform(-0.08, 0.08)) % 1.0
        cols.append(
            colorsys.hsv_to_rgb(
                h, r.uniform(P["sat_min"], smax), min(max(v, 0.05), 0.95)
            )
        )
    r.shuffle(cols)
    return cols


def _metres(nt, obj):
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapn = nt.nodes.new("ShaderNodeMapping")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (
        max(d.x, 1e-3),
        max(d.y, 1e-3),
        max(d.z, 1e-3),
    )
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])
    return mapn.outputs["Vector"]


def _math(nt, op, a=None, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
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
    t.inputs["Scale"].default_value = scale
    t.inputs["Detail"].default_value = detail
    nt.links.new(vec, t.inputs["Vector"])
    return t.outputs["Fac"]


def _lum_factor(nt, obj, base_freq, rr):
    """Scalar brightness factor (socket) from the second layer, shading and grain."""
    P = _params()
    m = _metres(nt, obj)
    # second layer
    f = min(base_freq * rr.uniform(5, 10), P["fine_fmax"])
    c = rr.uniform(P["fine_c_lo"], P["fine_c_hi"])
    if rr.random() < 0.5:
        mask = _math(nt, "GREATER_THAN", _noise(nt, m, f, 1.0), 0.5)
    else:
        b = nt.nodes.new("ShaderNodeTexBrick")
        b.inputs["Scale"].default_value = f
        b.inputs["Color1"].default_value = (1, 1, 1, 1)
        b.inputs["Color2"].default_value = (1, 1, 1, 1)
        nt.links.new(m, b.inputs["Vector"])
        mask = b.outputs["Fac"]
    fac = _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", mask, c))
    _stats["fine"] = _stats.get("fine", 0) + 1
    # shading
    sh = P["shade"]
    s = _math(
        nt,
        "ADD",
        1.0,
        _math(
            nt,
            "MULTIPLY",
            _math(nt, "SUBTRACT", _noise(nt, m, rr.uniform(0.5, 2.0), 1.0), 0.5),
            2 * sh / 0.5,
        ),
    )
    s = _math(nt, "MAXIMUM", _math(nt, "MINIMUM", s, 1 + sh), 1 - sh)
    fac = _math(nt, "MULTIPLY", fac, s)
    # grain
    g = P["grain"]
    gn = _noise(nt, m, rr.uniform(P["grain_lo"], P["grain_hi"]), 2.0)
    fac = _math(
        nt,
        "MULTIPLY",
        fac,
        _math(
            nt,
            "ADD",
            1.0,
            _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", gn, 0.5), g / 0.072),
        ),
    )
    return fac


def _apply_lum(nt, color_sock, fac):
    """Base Color = color * fac (VectorMath SCALE: one scalar on all channels -> chroma unchanged)."""
    s = nt.nodes.new("ShaderNodeVectorMath")
    s.operation = "SCALE"
    nt.links.new(color_sock, s.inputs[0])
    nt.links.new(fac, s.inputs[3])
    return s.outputs["Vector"]


def _builder_v2(obj, scale, rot_z, r):
    """Build the v2 procedural material for obj and assign it; returns the pattern tag used for the stats."""
    import bpy

    mat = bpy.data.materials.new(f"spxv2_{obj.name[:40]}")
    mat.use_nodes = True
    nt = mat.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    mapn = nt.nodes.new("ShaderNodeMapping")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    d = obj.dimensions
    mapn.inputs["Scale"].default_value = (
        scale * max(d.x, 1e-3),
        scale * max(d.y, 1e-3),
        scale * max(d.z, 1e-3),
    )
    mapn.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
    nt.links.new(coord.outputs["Generated"], mapn.inputs["Vector"])

    u = r.random()
    kinds = ["noise", "wave", "brick"]
    kind = (
        "pure"
        if u < P_PURE
        else kinds[min(int((u - P_PURE) / (1 - P_PURE) * len(kinds)), len(kinds) - 1)]
    )
    k = 3 if kind == "brick" else r.randint(3, 5)
    pal = _palette(r, k)
    tex_s = r.uniform(1, 5)
    if kind in ("noise", "wave"):
        if kind == "noise":
            tex = nt.nodes.new("ShaderNodeTexNoise")
            lo, hi = 0.36, 0.60
        else:
            tex = nt.nodes.new("ShaderNodeTexWave")
            lo, hi = 0.15, 0.85
            tex.inputs["Distortion"].default_value = r.uniform(0, 10)
            tex.bands_direction = "X" if r.random() < 0.5 else "Y"
        tex.inputs["Scale"].default_value = tex_s
        nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.interpolation = "CONSTANT"
        steps = sorted(r.uniform(lo, hi) for _ in range(k - 1))
        cr.elements[0].position = 0.0
        cr.elements[0].color = (*pal[0], 1)
        cr.elements[1].position = steps[0]
        cr.elements[1].color = (*pal[1], 1)
        for i in range(2, k):
            e = cr.elements.new(steps[i - 1])
            e.color = (*pal[i], 1)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        col = ramp.outputs["Color"]
    elif kind == "brick":
        tex = nt.nodes.new("ShaderNodeTexBrick")
        tex.inputs["Scale"].default_value = tex_s
        tex.inputs["Color1"].default_value = (*pal[0], 1)
        tex.inputs["Color2"].default_value = (*pal[1], 1)
        tex.inputs["Mortar"].default_value = (*pal[2], 1)
        nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"])
        col = tex.outputs["Color"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs["Color"].default_value = (*pal[0], 1)
        col = rgb.outputs["Color"]

    rr = _rng2(obj, "layers")
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(col, bw.inputs["Color"])
    nt.links.new(
        _apply_lum(nt, col, _lum_factor(nt, obj, scale * tex_s, rr)),
        bsdf.inputs["Base Color"],
    )
    bump = nt.nodes.new("ShaderNodeBump")
    P = _params()
    bump.inputs["Strength"].default_value = P["bump"]
    bump.inputs["Distance"].default_value = P["bump_dist"]
    nt.links.new(bw.outputs["Val"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    def setin(name, v):
        """Set a Principled BSDF input if the socket exists."""
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = v

    r0 = r.uniform(0.5, 0.9)
    nt.links.new(
        _math(
            nt,
            "MAXIMUM",
            _math(
                nt,
                "MINIMUM",
                _math(
                    nt,
                    "ADD",
                    r0,
                    _math(
                        nt,
                        "MULTIPLY",
                        _math(nt, "SUBTRACT", bw.outputs["Val"], 0.5),
                        0.15,
                    ),
                ),
                1.0,
            ),
            0.05,
        ),
        bsdf.inputs["Roughness"],
    )
    setin("Metallic", 0.0)
    setin("Specular", r.uniform(0.2, 0.5))
    setin("Specular IOR Level", r.uniform(0.2, 0.5))
    setin("Alpha", 1.0)
    setin("Transmission", 0.0)
    setin("Transmission Weight", 0.0)
    setin("Emission Strength", 0.0)
    try:
        mat.blend_method = "OPAQUE"
    except (AttributeError, TypeError):
        pass
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    _add_bump(obj, mat)  # SimpleProc bump shader
    return f"v2:{kind}:k{k}"


def _material(obj, scale, rot_z, r):
    """Build obj's material via _builder_v2 and count it in _stats."""
    _stats["total"] += 1
    k = _builder_v2(obj, scale, rot_z, r)
    kk = k.split(":")[1]
    _stats[kk] = _stats.get(kk, 0) + 1
    return k
