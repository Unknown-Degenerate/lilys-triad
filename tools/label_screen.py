#!/usr/bin/env python3
"""Teach the bot what an UNKNOWN screen is and what to do on it.

  # 1. find the frame the bot saved (it writes one per UNKNOWN screen)
  ls logs/feedback/unknown_*.png

  # 2. teach it: wait it out, or press a key
  python3 tools/label_screen.py logs/feedback/unknown_99_00000.png --label WORLD_GEN --action wait
  python3 tools/label_screen.py logs/feedback/unknown_99_00003.png --label SOME_POPUP --action key:Return

  # 3. check / manage
  python3 tools/label_screen.py --list
  python3 tools/label_screen.py --test some_frame.png        # what would it match?
  python3 tools/label_screen.py --remove WORLD_GEN

Labels live in screen_labels.json (override with --file or SCREEN_LABELS). Running workers
reload it every ~5 s, so you can add labels while training; no restart needed.
Several example frames of the same screen can share a label (run it once per frame).
Keys are xdotool names: Return, Escape, space, n, y, Down ...
"""
import argparse
import importlib.util
import json
import os
import sys

import cv2

here = os.path.dirname(os.path.abspath(__file__))
spec_path = os.path.join(here, "..", "roguebot", "adapters", "screen_labels.py")
spec = importlib.util.spec_from_file_location("screen_labels", spec_path)
sl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sl)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image", nargs="?")
ap.add_argument("--label")
ap.add_argument("--action", default="wait", help="wait | key:<xdotool key>")
ap.add_argument("--min-iou", type=float, default=sl.MATCH_IOU,
                help="how closely a frame must match (0-1, default %(default)s)")
ap.add_argument("--file", default=os.environ.get("SCREEN_LABELS", "screen_labels.json"))
ap.add_argument("--list", action="store_true")
ap.add_argument("--remove")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()


def load():
    return json.load(open(a.file, encoding="utf-8")) if os.path.exists(a.file) else {"screens": []}


def save(d):
    json.dump(d, open(a.file, "w", encoding="utf-8"), indent=1)


if a.list:
    for e in load()["screens"]:
        print(f"{e['label']:20s} action={e['action']:12s} min_iou={e.get('min_iou', sl.MATCH_IOU)}")
    sys.exit()
if a.remove:
    d = load()
    n = len(d["screens"])
    d["screens"] = [e for e in d["screens"] if e["label"] != a.remove]
    save(d)
    print(f"removed {n - len(d['screens'])} entr(y/ies) named {a.remove}")
    sys.exit()
if not a.image:
    ap.error("give an image (or --list / --remove)")
frame = cv2.imread(a.image)
if frame is None:
    sys.exit(f"cannot read {a.image}")
if frame.shape[:2] != (1080, 1920):
    print(f"warning: frame is {frame.shape[1]}x{frame.shape[0]}; the bot captures 1920x1080")

if a.test:
    labels = sl.ScreenLabels(a.file)
    print(labels.match(frame) or "no taught screen matches")
    sys.exit()
if not a.label:
    ap.error("--label is required")
if not (a.action == "wait" or a.action.startswith("key:")):
    ap.error("--action must be 'wait' or 'key:<name>'")

d = load()
d["screens"].append({"label": a.label, "action": a.action, "min_iou": a.min_iou,
                     "signature": sl.pack(sl.signature(frame)), "source": os.path.basename(a.image)})
save(d)
print(f"saved '{a.label}' ({a.action}) -> {a.file}; {len(d['screens'])} taught screen(s) total")
