"""Render stage, open-sky (skm / sko / drv) rooms (= generate_indoors_sky_spxv2 -> generate_indoors_sky ->
generate_indoors_dist -> generate_indoors_spx).  infinigen first, then the material hooks, the SPX texture hook and the
camera / shutter hooks, then the sky hook.
  get_cmd.driver_script=infinigen_examples.dancing_things.generate_open     (DIST_TEX=spx required)"""
import logging
import os

if os.environ.get("DIST_TEX", "").lower() != "spx":
    raise SystemExit("generate_indoors_sky_spxv2 needs DIST_TEX=spx")

from infinigen_examples.generate_indoors import main, get_parser  # noqa: E402,F401
from infinigen.core import init  # noqa: E402

from . import textures  # noqa: E402
textures.install()                  # SPX-v2 builder (was spxv2_hooks.install())

# ---- texture hook (was generate_indoors_spx, imported by generate_indoors_dist under DIST_TEX=spx)
logger = logging.getLogger(__name__)
_on = lambda k: os.environ.get(k, "0") not in ("0", "", "false", "False")

if _on("SPX_TEX"):
    textures.install_spx_tex()

logger.warning(
    f"generate_indoors_spx: SPX_TEX={_on('SPX_TEX')} "
    f"WALL_P={os.environ.get('FB_TEX_WALL_P','')} "
    f"SURFACES={os.environ.get('FB_TEX_SURFACES','')}"
)

# ---- camera / shutter hooks (was generate_indoors_dist)
from . import hooks_camera  # noqa: E402
if os.environ.get("FB_CAM_HI", "") not in ("", "0"):
    hooks_camera.install_camspeed()
if os.environ.get("FB_SHUT_MODE", "") != "":
    hooks_camera.install_shutter()
logger.warning("generate_indoors_dist: DIST_TEX=%s CAM=%s-%s SHUT_MODE=%s SIGMA=%s HI=%s",
               os.environ.get("DIST_TEX", "none").lower(), os.environ.get("FB_CAM_LO", "-"), os.environ.get("FB_CAM_HI", "-"),
               os.environ.get("FB_SHUT_MODE", "-"), os.environ.get("FB_SHUT_SIGMA", "-"),
               os.environ.get("FB_SHUT_HI", "-"))

# ---- sky hook (was generate_indoors_sky)
from . import hooks_sky as sky_hooks  # noqa: E402

sky_hooks.install()          # last, so it wraps outside the texture wrapper

logging.getLogger(__name__).warning("generate_indoors_sky_spxv2: sky + SPX-v2")

if __name__ == "__main__":
    args = init.parse_args_blender(get_parser())
    logging.getLogger("infinigen").setLevel(logging.INFO)
    logging.getLogger("infinigen.core.nodes.node_wrangler").setLevel(logging.CRITICAL)
    main(args)
