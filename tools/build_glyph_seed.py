#!/usr/bin/env python3
"""Build glyph_seed.json (mask -> character) from real 1080p captures.

  python3 tools/build_glyph_seed.py frame1.png frame2.png ... --out glyph_seed.json

Each text run in each frame is rendered from its glyph masks (clean black-on-white, so
colours and backgrounds do not matter), read with Tesseract once, and its characters
are paired with the cells by position. A mask is accepted only when several runs agree.
Needs Tesseract; the running bot does not (it only loads the JSON).
Prints a report (character, votes, ASCII art) so wrong labels are easy to spot.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import pytesseract

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "roguebot", "adapters"))
import glyph_reader as gr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("frames", nargs="+")
ap.add_argument("--out", default="glyph_seed.json")
ap.add_argument("--min-votes", type=int, default=2)
ap.add_argument("-v", action="store_true", help="print the ASCII art of every glyph")
ap.add_argument("--truth", help="JSON list of {frame,row,col,text}: hand-verified lines (position may be off by 1)")
ap.add_argument("--extra", help="JSON {hexkey: char} to merge in (hand-verified glyphs)")
a = ap.parse_args()

votes = defaultdict(Counter)
art = {}

# In gameplay frames only these grid rectangles (col0, row0, cols, rows) hold text; the
# map in between is textured and would produce junk "glyphs". Menus use the whole screen.
GAMEPLAY_TEXT = [(51, 0, 13, 24),   # right HUD (Hall/HP/LV/AC/Stealth/Noise/Arts/Commands)
                 (0, 0, 14, 7),     # top-left status + legend
                 (0, 20, 50, 10)]   # message line / prompts


def clean_glyph(m):
    """Real font glyphs keep row 0 and column 9 empty (descenders may use row 11);
    texture and art do not."""
    return m.any() and not (m[0].any() or m[:, -1].any()) and m.sum() <= 70


def in_text_area(frame_is_gameplay, r, c):
    if not frame_is_gameplay:
        return c < 32          # menus: the throne portrait fills the right half
    return any(x <= c < x + w and y <= r < y + h for x, y, w, h in GAMEPLAY_TEXT)

for path in a.frames:
    f = cv2.imread(path)
    if f is None or f.shape[:2] != (1080, 1920):
        continue
    masks, fg, bg = gr.cell_masks(f, 0, 0, 64, 30)
    ne = masks.any(axis=(2, 3))
    is_play = os.path.basename(path).startswith("progress_")
    for r in range(30):
        for c0, c1 in gr._line_spans(ne[r], max_gap=2):
            if c1 - c0 + 1 < 3 or not in_text_area(is_play, r, c0):
                continue
            cells = [masks[r, c] for c in range(c0, c1 + 1)]
            strip = np.concatenate([np.pad(m, ((0, 0), (1, 1))) for m in cells], axis=1)
            img = cv2.resize((~strip).astype(np.uint8) * 255, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            txt = pytesseract.image_to_string(img, config="--oem 3 --psm 7").strip()
            chars = [ch for ch in txt if not ch.isspace()]
            glyph_cells = [i for i, m in enumerate(cells) if m.any()]
            if len(chars) != len(glyph_cells) or not all(clean_glyph(cells[i]) for i in glyph_cells):
                continue
            for i, ch in zip(glyph_cells, chars):
                k = gr.mask_key(cells[i])
                votes[k][ch] += 1
                art[k] = gr.mask_art(cells[i])

seed = {}
verified = {}
conflicts = []
poisoned = set()
if a.truth:
    frames_dir = os.path.dirname(os.path.abspath(a.frames[0]))
    def try_place(f, t, want):
        """-> (placement | None, reason). placement = (masks, row, col0)."""
        exact = t.get("exact", False)
        offsets = [tuple(t["off"])] if "off" in t else (gr.OFFSETS if exact else [(0, 0)])
        reason = ""
        for off in offsets:
            masks, fg, bg = gr.cell_masks(f, 0, 0, 64, 30, *off)
            ne = masks.any(axis=(2, 3))
            for dr in ((0,) if exact else (0, -1, 1)):
                for dc in ((0,) if exact else (0, -1, 1, -2, 2)):
                    r, c0 = t["row"] + dr, t["col"] + dc
                    if c0 < 0 or c0 + len(want) > 64 or not (0 <= r < 30):
                        continue
                    got = [bool(ne[r, c0 + i]) for i in range(len(want))]
                    if got != want:
                        bad = [i for i in range(len(want)) if got[i] != want[i]]
                        reason = f"blank/non-blank pattern differs at text index {bad[:6]} ({[t['text'][i] for i in bad[:6]]})"
                        continue
                    unclean = [i for i, w in enumerate(want) if w and not clean_glyph(masks[r, c0 + i])]
                    if unclean:
                        reason = f"glyph(s) rejected as unclean at index {unclean[:6]} ({[t['text'][i] for i in unclean[:6]]})"
                        continue
                    return (masks, r, c0), ""
        return None, reason

    for t in json.load(open(a.truth, encoding="utf-8")):
        f = cv2.imread(os.path.join(frames_dir, t["frame"]))
        want = [ch != " " for ch in t["text"]]
        placement, reason = try_place(f, t, want)
        if placement is None:
            print(f"!! truth line not found near row {t['row']} col {t['col']}: {t['text']!r} in {t['frame']} -- {reason}")
            continue
        masks, r, c0 = placement
        for i, ch in enumerate(t["text"]):
            if ch == " ":
                continue
            k = gr.mask_key(masks[r, c0 + i])
            art[k] = gr.mask_art(masks[r, c0 + i])
            if verified.get(k, ch) != ch:
                conflicts.append((t["text"], ch, verified[k]))
                poisoned.add(k)
            verified[k] = ch
    seed.update({k: v for k, v in verified.items() if k not in poisoned})
    for c in conflicts:
        print("!! conflicting truth:", c)
if a.extra:
    seed.update(json.load(open(a.extra)))
report = []
for k, cnt in votes.items():
    if k in seed:
        continue
    ch, n = cnt.most_common(1)[0]
    others = sum(cnt.values()) - n
    status = "OK " if (n >= a.min_votes and n > 2 * others) else "?? "
    if status == "OK ":
        seed[k] = ch
    report.append((ch, n, dict(cnt), status, k))
json.dump({"glyphs": seed}, open(a.out, "w"), indent=0)
report.sort(key=lambda r: (r[0], -r[1]))
for ch, n, cnt, status, k in report:
    print(f"{status}{ch!r} votes={cnt}")
    if status != "OK " or a.v:
        print(art[k])
print(f"\n{len(seed)} glyphs written to {a.out}; {sum(1 for r in report if r[3] != 'OK ')} uncertain (not written)")
