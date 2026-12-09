#!/usr/bin/env python
"""Stratified shutter table for a fixed seed list.  NEW FILE.
Target: g ~ N(0, SIGMA), shutter = clamp(g, 0, HI); g <= 0 -> motion blur OFF.
Independent draws on 24 scenes landed 10 sharp / 9 partial / 5 at HI (target
12 / 10 / 2).  Stratified: seed i of a seeded permutation gets the (i+0.5)/N
quantile, so the N scenes reproduce the target shares as closely as N allows.
Explicit clamp (NOT infinigen's clip_gaussian, which may resample instead of clamp).
    python make_shutter_table.py OUT.json SEED_DIR [SIGMA 0.2] [HI 0.30]"""
import json, os, random, sys
from statistics import NormalDist
out, seed_dir = sys.argv[1], sys.argv[2]
sig = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
hi = float(sys.argv[4]) if len(sys.argv) > 4 else 0.30
seeds = sorted(os.listdir(seed_dir)); N = len(seeds)
perm = seeds[:]; random.Random("dist_shutter_strat").shuffle(perm)
tab = {}
for i, s in enumerate(perm):
    g = sig * NormalDist().inv_cdf((i + 0.5) / N)
    tab[s] = {"sharp": g <= 0.0, "shutter": round(min(max(g, 0.0), hi), 4), "g": round(g, 4)}
meta = {"rule": f"stratified clamp(N(0,{sig}),0,{hi}); g<=0 -> blur off", "n": N}
json.dump({"meta": meta, "table": tab}, open(out, "w"), indent=1, sort_keys=True)
sh = sum(v["sharp"] for v in tab.values()); top = sum(v["shutter"] >= hi and not v["sharp"] for v in tab.values())
print(f"{out}: {N} seeds  sharp {sh}  partial {N-sh-top}  at {hi}: {top}")
