# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors:
# - Stamatis Alexandropoulos


"""Per-scene motion blur table for a fixed list of seeds.

Each scene gets a shutter value from g ~ N(0, SIGMA), clamped to [0, HI].
g <= 0 means the scene is sharp (motion blur off); g >= HI gives shutter = HI.

The values are stratified, not drawn independently: the seeds are shuffled
with a fixed random seed, and seed i gets the (i + 0.5) / N quantile of the
normal.

It runs with
    python make_shutter_table.py OUT.json SEED_DIR [SIGMA 0.2] [HI 0.30]

manage_jobs.py --shutter_table PATH calls write_table() on its seed list when
PATH does not exist."""

import json
import os
import random
import sys
from statistics import NormalDist


def make_table(seeds, sig=0.2, hi=0.30):
    seeds = sorted(seeds)
    N = len(seeds)
    perm = seeds[:]
    random.Random("dist_shutter_strat").shuffle(perm)
    tab = {}
    for i, s in enumerate(perm):
        g = sig * NormalDist().inv_cdf((i + 0.5) / N)
        tab[s] = {
            "sharp": g <= 0.0,
            "shutter": round(min(max(g, 0.0), hi), 4),
            "g": round(g, 4),
        }
    meta = {"rule": f"stratified clamp(N(0,{sig}),0,{hi}); g<=0 -> blur off", "n": N}
    return {"meta": meta, "table": tab}


def write_table(out, seeds, sig=0.2, hi=0.30):
    d = make_table(seeds, sig, hi)
    tab = d["table"]
    N = d["meta"]["n"]
    json.dump(d, open(out, "w"), indent=1, sort_keys=True)
    sh = sum(v["sharp"] for v in tab.values())
    top = sum(v["shutter"] >= hi and not v["sharp"] for v in tab.values())
    print(f"{out}: {N} seeds  sharp {sh}  partial {N - sh - top}  at {hi}: {top}")


if __name__ == "__main__":
    out, seed_dir = sys.argv[1], sys.argv[2]
    sig = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    hi = float(sys.argv[4]) if len(sys.argv) > 4 else 0.30
    write_table(out, os.listdir(seed_dir), sig, hi)
