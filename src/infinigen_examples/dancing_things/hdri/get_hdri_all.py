# Copyright (C) 2024, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Stamatis Alexandropoulos

"""Download the exact HDRI set used for the DancingThings renders (Poly Haven skies, CC0).

  python hdri/get_hdri_all.py DEST
"""

import hashlib
import json
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "dancingthings-hdri"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dst):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(dst + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dst + ".part", dst)


def main(dest):
    for sub in ("hdri_day_all", "hdri_night"):
        src, out = os.path.join(HERE, sub), os.path.join(dest, sub)
        os.makedirs(out, exist_ok=True)
        man = json.load(open(os.path.join(src, "manifest.json")))["assets"]
        for i, (asset, a) in enumerate(sorted(man.items()), 1):
            dst = os.path.join(out, a["file"])
            if os.path.isfile(dst) and os.path.getsize(dst) == a["size"] and md5(dst) == a["md5"]:
                print(f"{sub} {i}/{len(man)} {a['file']} ok", flush=True)
                continue
            info = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers=UA), timeout=60))
            fetch(info["hdri"]["4k"]["hdr"]["url"], dst)
            if md5(dst) != a["md5"]:
                raise SystemExit(f"md5 mismatch for {dst}; delete it and rerun")
            print(f"{sub} {i}/{len(man)} {a['file']} downloaded", flush=True)
        for j in ("stats.json", "manifest.json"):
            shutil.copy2(os.path.join(src, j), out)
        print(f"{out}: {len(man)} panoramas", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
