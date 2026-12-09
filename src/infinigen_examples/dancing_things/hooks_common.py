"""Shared helpers for the DancingThings hooks (spx_hooks, dist_hooks, sky_hooks, drive_hooks, rigid_hooks).

DETERMINISM
  Every draw comes from random.Random(f"{--seed}|{tag}"), so per-scene values are IDENTICAL across the
  render chunks of a scene, which are separate processes.  The global RNG is never touched, so infinigen's
  own sampling is bit-identical to the baseline.
"""

import os
import random
import sys


def _scene_seed():
    for i, a in enumerate(sys.argv):
        if a == "--seed" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--seed="):
            return a.split("=", 1)[1]
    return os.environ.get("FB_SEED", "fb030")


def _rng(tag):
    return random.Random(f"{_scene_seed()}|{tag}")


def _f(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env(name, default):
    """os.environ.get(name, default) is WRONG for these: a set-but-empty variable (e.g. `export FB_TEX_SURFACES=`)
    never falls back to the default.  _f() already had this right."""
    v = os.environ.get(name)
    return default if v in (None, "") else v


def _on(name):
    return os.environ.get(name, "0") not in ("0", "", "false", "False")


def _A():
    from infinigen_examples import animate_scene

    return animate_scene


def _is_dynamic(obj):
    if obj.type != "MESH":
        return False
    if obj.animation_data is not None and obj.animation_data.action is not None:
        return True
    sk = getattr(obj.data, "shape_keys", None)
    return sk is not None and sk.animation_data is not None
