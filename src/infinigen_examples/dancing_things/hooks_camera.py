"""Distribution hooks: camera speed (coarse) and motion-blur shutter (render).

Both hooks work by replacing a Python attribute at import time; infinigen itself is untouched.

CAMERA SPEED  (coarse; the camera path is baked into coarse/scene.blend)
  FB_CAM_LO / FB_CAM_HI     per-scene level, LOG-uniform in [LO, HI] m/s
  FB_CAM_JIT_LO / _HI       per-waypoint multiplier, uniform (default 0.7-1.3)
  infinigen/core/util/rrt.py AnimPolicyRRT.__call__ does
      speed = random_general(self.speed)            # once per waypoint
  so the wrapper sets self.speed = ('uniform', v, v) just before each call.
  random_general then returns v and consumes exactly ONE numpy draw, the same as
  the baseline ('uniform', 1, 2) -- infinigen's global RNG stream is unchanged.

SHUTTER  (render; per scene, identical across the render chunks of a scene)
  FB_SHUT_MODE=table   per-seed values from FB_SHUT_TABLE (make_shutter_table.py:
                       stratified clamp(N(0,0.2),0,0.30))
  Wraps infinigen2.exporters.render_eevee.render_eevee (called by attribute
  lookup in execute_tasks.py) and sets scene.render.use_motion_blur plus the
  motion_blur_shutter argument.  The flow pass goes through
  render_eevee_ground_truth, which is NOT wrapped, so labels are unaffected.

DETERMINISM
  Every draw comes from fb030_hooks._rng(tag) == random.Random(f"{seed}|{tag}"),
  seeded by the scene --seed.
"""
import logging
import math
import os

from . import hooks_common as FH

logger = logging.getLogger(__name__)


def camspeed_level():
    lo, hi = FH._f("FB_CAM_LO", 1.0), FH._f("FB_CAM_HI", 6.0)
    level = math.exp(FH._rng("dist_camspeed").uniform(math.log(lo), math.log(hi)))
    return level, lo, hi


def shutter_draw():
    """-> (sharp, shutter, desc)"""
    mode = FH._env("FB_SHUT_MODE", "table").lower()
    if mode != "table":
        raise SystemExit(f"dist_hooks: FB_SHUT_MODE must be table, got {mode!r}")
    import json
    path = FH._env("FB_SHUT_TABLE", "")
    d = json.load(open(path)); seed = FH._scene_seed()
    if seed not in d["table"]:
        raise SystemExit(f"dist_hooks: seed {seed} not in shutter table {path}")
    e = d["table"][seed]
    return bool(e["sharp"]), float(e["shutter"]), f"table {os.path.basename(path)}: {d['meta']['rule']}"


def install_camspeed():
    from infinigen.core.util import rrt

    cls = rrt.AnimPolicyRRT
    if getattr(cls.__call__, "_dist_cam", False):
        return
    level, lo, hi = camspeed_level()
    jlo, jhi = FH._f("FB_CAM_JIT_LO", 0.7), FH._f("FB_CAM_JIT_HI", 1.3)
    jit = FH._rng("dist_camspeed_jitter")
    orig = cls.__call__
    st = {"n": 0, "sum": 0.0}

    def wrapped(self, *a, **kw):
        v = level * jit.uniform(jlo, jhi)
        self.speed = ("uniform", v, v)
        st["n"] += 1; st["sum"] += v
        if st["n"] <= 3 or st["n"] % 25 == 0:
            logger.warning("dist_hooks: CAMSPEED waypoint %d speed %.3f m/s (level %.3f, mean so far %.3f)",
                           st["n"], v, level, st["sum"] / st["n"])
        return orig(self, *a, **kw)

    wrapped._dist_cam = True
    cls.__call__ = wrapped
    logger.warning("dist_hooks: CAMSPEED on  seed=%s  level=%.3f m/s  (log-uniform [%.2f, %.2f], "
                   "per-waypoint x[%.2f, %.2f])", FH._scene_seed(), level, lo, hi, jlo, jhi)


def install_shutter():
    import bpy
    from infinigen2.exporters import render_eevee as EE

    orig = EE.render_eevee
    if getattr(orig, "_dist_shut", False):
        return
    sharp, shut, desc = shutter_draw()

    def wrapped(*a, **kw):
        sc = bpy.context.scene
        if sharp:
            sc.render.use_motion_blur = False
            kw["motion_blur_shutter"] = None
        else:
            sc.render.use_motion_blur = True
            kw["motion_blur_shutter"] = shut
        logger.warning("dist_hooks: SHUTTER seed=%s sharp=%s shutter=%s use_motion_blur=%s",
                       FH._scene_seed(), sharp, "off" if sharp else f"{shut:.3f}",
                       sc.render.use_motion_blur)
        return orig(*a, **kw)

    wrapped._dist_shut = True
    EE.render_eevee = wrapped
    logger.warning("dist_hooks: SHUTTER on  seed=%s  sharp=%s  shutter=%s  (%s)",
                   FH._scene_seed(), sharp, "off" if sharp else f"{shut:.3f}", desc)
