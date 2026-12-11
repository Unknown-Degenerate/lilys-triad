#!/usr/bin/env python3
"""Time the perception pipeline on saved 1080p frames, no game or display needed.

  python3 tools/profile_frame.py --root /path/to/project  frames/*.png [--repeat 3] [--ocr-calls]

--root is the project directory that contains roguebot/ (and tileset.png for the old
template map parser). Run it once against the old tree and once against the new one to
compare. Reports ms per process_frame() and how many OCR calls each frame needed.
"""
import argparse
import importlib
import os
import statistics
import sys
import tempfile
import time
import types

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("frames", nargs="+")
ap.add_argument("--root", required=True)
ap.add_argument("--repeat", type=int, default=3)
ap.add_argument("--ocr-calls", action="store_true", help="print every OCR call's size and time")
a = ap.parse_args()

os.environ.setdefault("GLYPHS_LEARNED", os.path.join(tempfile.mkdtemp(), "glyphs_learned.json"))
try:
    import mss  # noqa: F401
except ImportError:                                   # no display needed: we feed frames ourselves
    m = types.ModuleType("mss")
    m.mss = lambda: types.SimpleNamespace(monitors=[None, {"left": 0, "top": 0, "width": 1920, "height": 1080}])
    sys.modules["mss"] = m
sys.path.insert(0, a.root)
os.chdir(a.root)
sp = importlib.import_module("roguebot.adapters.screen_parser")

# count Tesseract / backend calls
import pytesseract  # noqa: E402
calls = []
_orig = pytesseract.image_to_string


def counted(img, *args, **kw):
    t = time.perf_counter()
    r = _orig(img, *args, **kw)
    calls.append((img.shape, time.perf_counter() - t))
    return r


pytesseract.image_to_string = counted

parser = sp.MonsterLilyScreenParser(None)
cur = {"f": None}
parser.capture = lambda: cur["f"]

print(f"{'frame':34s} {'screen':13s} {'ms/frame':>9s} {'tess calls':>10s}  parsed")
tot = []
for path in a.frames:
    f = cv2.imread(path)
    if f is None or f.shape[:2] != (1080, 1920):
        continue
    times, n_calls = [], 0
    for i in range(a.repeat):
        cur["f"] = f.copy()
        if i == 0 and hasattr(parser, "ocr") and hasattr(parser.ocr, "_memo"):
            parser.ocr._memo.clear()
        parser.last_frame_hash = None
        calls.clear()
        t = time.perf_counter()
        st, _ = parser.process_frame()
        times.append((time.perf_counter() - t) * 1000)
        if i == 0:
            n_calls = len(calls)
            first = st
            if a.ocr_calls:
                for shp, dt in calls:
                    print(f"      tesseract {shp} {dt*1000:.0f} ms")
    tot.append(times[0])
    ui = first.get("ui", {})
    extra = ""
    if first["screen_type"] == "GAMEPLAY":
        grid = first["map"]
        cells = sum(1 for r in grid for c in r if c.strip())
        extra = (f"HP {ui.get('hp')}/{ui.get('max_hp')} LV{ui.get('level')} floor {ui.get('floor')} "
                 f"detected={ui.get('detected')} legend={first['enemy_legend']} map_cells={cells}")
    print(f"{os.path.basename(path):34s} {first['screen_type']:13s} {statistics.median(times):9.0f} {n_calls:10d}  {extra}")
print(f"\nfirst-call mean: {statistics.mean(tot):.0f} ms/frame over {len(tot)} frames")
