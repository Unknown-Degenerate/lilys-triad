"""Teach the glyph reader map cells (not text) from screenshots: the altar tile, the ring of ornaments.

  python3 tools/learn_cells.py DIR            # dry run
  python3 tools/learn_cells.py DIR --write    # merge into roguebot/adapters/glyph_seed.json

DIR holds the images named in tools/cell_truth.json (normalised 1920x1080 frames, e.g. tests/frames/shots).
A cell whose mask is already in the dictionary under another character is reported, not overwritten.
"""
import json
import os
import sys
import tempfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "roguebot", "adapters"))
os.environ.setdefault("GLYPHS_LEARNED", os.path.join(tempfile.mkdtemp(), "none.json"))
from glyph_reader import GlyphReader, cell_masks, mask_key, normalise  # noqa: E402

SEED = os.path.join(HERE, "..", "roguebot", "adapters", "glyph_seed.json")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    directory = sys.argv[1]
    truth = json.load(open(os.path.join(HERE, "cell_truth.json"), encoding="utf-8"))["cells"]
    reader, seed = GlyphReader(), json.load(open(SEED, encoding="utf-8"))
    learned = {}
    for cell in truth:
        path = os.path.join(directory, cell["image"])
        if not os.path.exists(path):
            print("  missing:", cell["image"])
            continue
        masks, _, _ = cell_masks(normalise(cv2.imread(path)), 12, 6, 27, 12)
        key = mask_key(masks[cell["y"], cell["x"]])
        known = reader.dict.get(key)
        if known not in (None, cell["char"]):
            print(f"  CONFLICT {cell['image']} ({cell['x']},{cell['y']}): dictionary says {known!r}, truth {cell['char']!r}")
        learned[key] = cell["char"]
    new = {k: v for k, v in learned.items() if seed["glyphs"].get(k) != v}
    print(f"{len(learned)} distinct cell shapes; {len(new)} new or changed")
    if "--write" in sys.argv:
        seed["glyphs"].update(new)
        json.dump(seed, open(SEED, "w", encoding="utf-8"), indent=0)
        print("written")
