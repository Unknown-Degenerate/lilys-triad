"""Teach the glyph reader characters it cannot decode yet, from screenshots whose text you know.

  python3 tools/harvest_glyphs.py DIR [DIR...]            # dry run: what would be learned
  python3 tools/harvest_glyphs.py DIR [DIR...] --write    # merge into roguebot/adapters/glyph_seed.json

Mis-mapped glyphs (a known glyph that decodes wrongly) are reported and corrected with --write.
DIR holds the screenshots named in tools/glyph_truth.json (any 16:9 game picture, letterbox allowed).
A row is used only when exactly one expected line of that image fits it: same number of glyphs and the
same character wherever the reader already knows it. Glyphs the reader could not decode ('?') then take
the character from the expected line. Conflicts are reported and skipped.
"""
import json
import os
import sys
import tempfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "roguebot", "adapters"))
os.environ.setdefault("GLYPHS_LEARNED", os.path.join(tempfile.mkdtemp(), "none.json"))
from glyph_reader import GlyphReader, normalise  # noqa: E402

SEED = os.path.join(HERE, "..", "roguebot", "adapters", "glyph_seed.json")


def row_cells(row):
    """[(col, mask_key, char)] for the glyph cells of a row, without the dialog border on the far right."""
    cells = [(c, k, row["chars"][c - row["col0"]]) for c, k in row["keys"] if 0 <= c - row["col0"] < len(row["chars"])]
    while cells and cells[-1][2] == "|" and cells[-1][0] >= row["col0"] + row["ncols"] - 2:
        cells.pop()
    while cells and cells[0][2] == "|" and cells[0][0] <= row["col0"] + 1:
        cells.pop(0)
    return cells


def fits(cells, line):
    want = [ch for ch in line if not ch.isspace()]
    return len(want) == len(cells) and all(c == "?" or c == w for (_, _, c), w in zip(cells, want)), want


def near(cells, line, max_wrong=2):
    """Rows that fit a line except for 1-2 *known* glyphs: those glyphs are mis-mapped in the dictionary."""
    want = [ch for ch in line if not ch.isspace()]
    if len(want) != len(cells):
        return None
    bad = [((k), c, w) for (_, k, c), w in zip(cells, want) if c != "?" and c != w]
    return bad if 0 < len(bad) <= max_wrong else None


def find(directories, name):
    for d in directories:
        path = os.path.join(d, name)
        if os.path.exists(path):
            return path
    return None


def harvest(directories, truth_path):
    truth = json.load(open(truth_path, encoding="utf-8"))["images"]
    reader = GlyphReader()
    learned, conflicts, wrong = {}, [], {}
    for name, spec in truth.items():
        path = find(directories, name)
        if not path:
            print(f"  missing: {name}")
            continue
        frame = normalise(cv2.imread(path))
        for part in [spec] + spec.get("also", []):
            _scan(reader, frame, name, part, learned, conflicts, wrong)
    return learned, conflicts, wrong


def _scan(reader, frame, name, spec, learned, conflicts, wrong):
    if True:
        for row in reader.read_rows(frame, *spec["region"]):
            cells = row_cells(row)
            cand = [b for b in (near(cells, ln) for ln in spec["lines"]) if b]
            if len(cand) == 1 and not any(c == "?" for _, _, c in cells):
                for key, was, should in cand[0]:
                    wrong[key] = (was, should)
            if not any(c == "?" for _, _, c in cells):
                continue
            matches = sorted({tuple(w) for ok, w in (fits(cells, ln) for ln in spec["lines"]) if ok})   # repeats count once
            if len(matches) != 1:
                continue
            for (_, key, c), ch in zip(cells, matches[0]):
                if c != "?":
                    continue
                if learned.get(key, ch) != ch:
                    conflicts.append((name, key, learned[key], ch))
                learned[key] = ch


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    found, conflicts, wrong = harvest(dirs, os.path.join(HERE, "glyph_truth.json"))
    seed = json.load(open(SEED, encoding="utf-8"))
    new = {k: v for k, v in found.items() if k not in seed["glyphs"]}
    print(f"learned {len(found)} glyph shapes -> characters: {''.join(sorted(set(found.values())))}")
    for c in conflicts:
        print("  CONFLICT", c)
    for key, (was, should) in wrong.items():
        print(f"  MIS-MAPPED glyph {key[:12]}...: decoded as {was!r}, the screenshot says {should!r}")
    if "--write" in sys.argv:
        seed["glyphs"].update(new)
        for key, (_, should) in wrong.items():
            if key in seed["glyphs"]:
                seed["glyphs"][key] = should
        json.dump(seed, open(SEED, "w", encoding="utf-8"), indent=0)
        print(f"wrote {len(new)} new entries to {SEED}")
    else:
        print(f"{len(new)} are new (use --write to merge)")
