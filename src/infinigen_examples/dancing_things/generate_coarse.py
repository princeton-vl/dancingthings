"""Coarse stage, indoor rooms (= generate_indoors_dist with DIST_TEX=none): stock indoor driver + camera-speed hook.

  get_cmd.driver_script=infinigen_examples.dancing_things.generate_coarse
  FB_CAM_HI set        -> camera-speed hook   (used at coarse)
  FB_SHUT_MODE set     -> shutter hook        (used at render)
"""
import logging
import os

from infinigen_examples.generate_indoors import main, get_parser  # noqa: E402
from infinigen.core import init  # noqa: E402

from . import hooks_camera  # noqa: E402

logger = logging.getLogger(__name__)
if os.environ.get("FB_CAM_HI", "") not in ("", "0"):
    hooks_camera.install_camspeed()
if os.environ.get("FB_SHUT_MODE", "") != "":
    hooks_camera.install_shutter()
logger.warning("generate_indoors_dist: DIST_TEX=%s CAM=%s-%s SHUT_MODE=%s SIGMA=%s HI=%s",
               os.environ.get("DIST_TEX", "none").lower(), os.environ.get("FB_CAM_LO", "-"), os.environ.get("FB_CAM_HI", "-"),
               os.environ.get("FB_SHUT_MODE", "-"), os.environ.get("FB_SHUT_SIGMA", "-"),
               os.environ.get("FB_SHUT_HI", "-"))

if __name__ == "__main__":
    args = init.parse_args_blender(get_parser())
    logging.getLogger("infinigen").setLevel(logging.INFO)
    logging.getLogger("infinigen.core.nodes.node_wrangler").setLevel(logging.CRITICAL)
    main(args)
