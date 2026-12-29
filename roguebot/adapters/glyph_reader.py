"""Exact text and map reading for Monster Lily, without OCR.

The game draws everything on a grid of 30x36 px cells at 1920x1080: a 10x12 logical
glyph scaled 3x with nearest-neighbour. A glyph is therefore fully described by a
120-bit mask, and the same font is used for the HUD, the message log, the legend and
the map. Looking a mask up in a dictionary is exact and takes microseconds, where
Tesseract needs ~0.1-0.5 s per call and is occasionally wrong.

  * GlyphDictionary  mask -> character, seeded from glyph_seed.json (shipped) and
                     extended at run time by learn_from_text() / glyphs_learned.json.
  * read_region()    decode a grid-aligned rectangle into text lines.
  * read_map()       decode the map window into the grid the env expects.

Cells whose mask is not in the dictionary are reported as unknown so the caller can
fall back to OCR for that region (and feed the OCR text back through learn_from_text).
"""
import json
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

CELL_W, CELL_H = 30, 36          # px at 1920x1080
LW, LH = 10, 12                  # logical glyph size (CELL / 3)
BG_DIFF = 40                     # colour distance that counts as "glyph pixel"
HERE = os.path.dirname(os.path.abspath(__file__))


def game_rect(frame):
    """Bounding box (x0, y0, x1, y1) of the 16:9 game picture inside a larger screenshot.

    The letterbox bars are pure black while the game's own background is dark but not black, so columns / rows
    that are mostly pure black are bars. A desktop screenshot may also show a taskbar or window chrome below
    the picture; the box is therefore trimmed to the 16:9 shape from its top-left corner.
    """
    h, w = frame.shape[:2]
    black = frame[::4, ::4].max(axis=2) <= 1
    cols = np.flatnonzero(black.mean(axis=0) < 0.5)
    rows = np.flatnonzero(black.mean(axis=1) < 0.5)
    if len(cols) == 0 or len(rows) == 0:
        return 0, 0, w, h
    x0, x1 = int(cols[0]) * 4, min(w, (int(cols[-1]) + 1) * 4)
    y0, y1 = int(rows[0]) * 4, min(h, (int(rows[-1]) + 1) * 4)
    if (x1 - x0) * 9 <= (y1 - y0) * 16:        # wider than tall enough: extra chrome below (taskbar...)
        y1 = y0 + (x1 - x0) * 9 // 16
    else:                                      # extra chrome to the side
        x1 = x0 + (y1 - y0) * 16 // 9
    return x0, y0, x1, y1


def normalise(frame):
    """Any 16:9 game picture -> 1920x1080 (the grid maths assumes 10x12 glyphs at 3x)."""
    h, w = frame.shape[:2]
    if (w, h) == (640, 360):
        return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    if (w, h) != (1920, 1080):
        x0, y0, x1, y1 = game_rect(frame)
        frame = frame[y0:y1, x0:x1]
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    return frame


def _load_cells():
    if os.getenv("ML_NATIVE_CELLS", "1") == "0":
        return None
    import ctypes as ct
    try:
        func = ct.CDLL(os.path.join(HERE, "_cells.so")).ml_cells
    except (OSError, AttributeError):
        return None
    func.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_int,
                     ct.c_void_p, ct.c_void_p, ct.c_void_p]
    func.restype = None
    return func


_native_cells = _load_cells()


def cell_masks(frame, col0, row0, cols, rows, dx=0, dy=0):
    """-> (masks bool[rows, cols, 12, 10], fg uint8[rows, cols, 3], bg uint8[rows, cols, 3]).

    dx, dy shift the sampling grid by that many *logical* pixels: the text inside dialog
    boxes is drawn one logical pixel off the global 10x12 grid.
    """
    x0, y0 = col0 * CELL_W + dx * 3, row0 * CELL_H + dy * 3
    sub = frame[max(0, y0):y0 + rows * CELL_H, max(0, x0):x0 + cols * CELL_W]
    if sub.shape[0] < rows * CELL_H or sub.shape[1] < cols * CELL_W:       # at the screen edge
        pad = np.zeros((rows * CELL_H, cols * CELL_W, 3), frame.dtype)
        pad[:sub.shape[0], :sub.shape[1]] = sub
        sub = pad
    small = sub[1::3, 1::3]                                   # centre of each 3x3 block
    if (_native_cells is not None and small.dtype == np.uint8
            and (LH, LW) == (12, 10) and rows > 0 and cols > 0
            and small.shape == (rows * LH, cols * LW, 3)):
        logical = np.ascontiguousarray(small)
        masks = np.empty((rows, cols, LH, LW), np.bool_)
        fg = np.empty((rows, cols, 3), np.uint8)
        bg = np.empty_like(fg)
        _native_cells(logical.ctypes.data, rows, cols, BG_DIFF,
                      masks.ctypes.data, fg.ctypes.data, bg.ctypes.data)
        return masks, fg, bg
    cells = small.reshape(rows, LH, cols, LW, 3).transpose(0, 2, 1, 3, 4).astype(np.int16)
    corners = np.stack([cells[:, :, 0, 0], cells[:, :, 0, -1],
                        cells[:, :, -1, 0], cells[:, :, -1, -1]], axis=2)
    bg = np.median(corners, axis=2)                           # glyphs keep a margin: corners = bg
    diff = np.abs(cells - bg[:, :, None, None, :]).max(axis=-1)
    masks = diff > BG_DIFF
    cnt = masks.sum(axis=(2, 3))
    fgsum = (cells * masks[..., None]).sum(axis=(2, 3))
    fg = np.where(cnt[..., None] > 0, fgsum / np.maximum(cnt, 1)[..., None], 0)
    return masks, fg.astype(np.uint8), bg.astype(np.uint8)


OFFSETS = [(0, 0), (1, 0), (-1, 0), (2, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1), (2, 1), (2, -1)]


def clean_cells(masks):
    """Real glyphs keep row 0 and the outer columns empty; a shifted grid breaks that."""
    ne = masks.any(axis=(2, 3))
    dirty = masks[:, :, 0, :].any(axis=2) | masks[:, :, :, 0].any(axis=2) | masks[:, :, :, -1].any(axis=2)
    return ne, dirty


def best_offset(frame, col0, row0, cols, rows):
    """Pick the sub-grid offset (dx, dy) under which the region's glyphs look like glyphs."""
    best, best_score = (0, 0), None
    for dx, dy in OFFSETS:
        masks, _, _ = cell_masks(frame, col0, row0, cols, rows, dx, dy)
        ne, dirty = clean_cells(masks)
        score = int((ne & ~dirty).sum()) - 3 * int((ne & dirty).sum())
        if best_score is None or score > best_score:
            best, best_score = (dx, dy), score
        if (dx, dy) == (0, 0) and not (ne & dirty).any():
            return (0, 0)                       # already clean on the global grid
    return best


def canonical(mask):
    """Shift a glyph horizontally so its left edge is in column 1.

    Dialog text is drawn a pixel or two off the global grid; this makes the dictionary key
    independent of that shift (vertical position is kept: it distinguishes e.g. . from ')."""
    cols = np.nonzero(mask.any(axis=0))[0]
    if len(cols) == 0:
        return mask
    shift = int(cols[0]) - 1
    if shift == 0:
        return mask
    out = np.zeros_like(mask)
    if shift > 0:
        out[:, :LW - shift] = mask[:, shift:]
    else:
        out[:, -shift:] = mask[:, :LW + shift]
    return out


def mask_key(mask):
    return np.packbits(canonical(mask).reshape(-1)).tobytes().hex()


def mask_art(mask):
    mask = canonical(mask)
    return "\n".join("".join("#" if v else "." for v in row) for row in mask)


class GlyphDictionary:
    """mask -> character, shared safely between the worker processes.

    Learned glyphs live in one file (default data/glyphs_learned.json, which docker-compose
    mounts as a volume so a rebuild or --force-recreate does not throw them away). Every
    worker merges with what is already on disk when it saves (under a file lock) and picks up
    other workers' glyphs when the file changes, so no worker overwrites another's work.
    """
    RELOAD_EVERY = 50           # lookups-batches between mtime checks (see maybe_reload)

    def __init__(self, seed_path=None, learned_path=None):
        self.seed_path = seed_path or os.path.join(HERE, "glyph_seed.json")
        self.learned_path = learned_path or os.environ.get("GLYPHS_LEARNED", os.path.join("data", "glyphs_learned.json"))
        self.map = {}
        self.votes = defaultdict(Counter)
        self._dirty = False
        self._mtime = None
        self._ticks = 0
        self.seed = self._load(self.seed_path)
        self.map.update(self.seed)
        self._merge_learned()

    @staticmethod
    def _load(path):
        try:
            return json.load(open(path, encoding="utf-8")).get("glyphs", {})
        except (OSError, ValueError):
            return {}

    def _stat(self):
        try:
            return os.stat(self.learned_path).st_mtime_ns
        except OSError:
            return None

    def _merge_learned(self):
        self._mtime = self._stat()
        for k, v in self._load(self.learned_path).items():
            self.map.setdefault(k, v)          # the seed and what this process already voted in win

    def maybe_reload(self):
        """Cheap: one stat() every RELOAD_EVERY calls; reload when another worker saved."""
        self._ticks += 1
        if self._ticks % self.RELOAD_EVERY == 0 and self._stat() != self._mtime:
            self._merge_learned()

    def get(self, key):
        return self.map.get(key)

    def vote(self, key, ch, need=3):
        if key in self.map:
            return
        self.votes[key][ch] += 1
        best, n = self.votes[key].most_common(1)[0]
        others = sum(self.votes[key].values()) - n
        if n >= need and n > 2 * others:
            self.map[key] = best
            self._dirty = True

    def save(self):
        if not self._dirty or self.learned_path == os.devnull:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.learned_path)), exist_ok=True)
            lock_path = self.learned_path + ".lock"
            with open(lock_path, "w") as lock:
                try:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX)
                except ImportError:                    # Windows: best effort without a lock
                    pass
                on_disk = self._load(self.learned_path)
                mine = {k: v for k, v in self.map.items() if k not in self.seed}
                on_disk.update({k: v for k, v in mine.items() if k not in on_disk})   # merge, never drop
                tmp = f"{self.learned_path}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"glyphs": on_disk}, f, indent=0)
                os.replace(tmp, self.learned_path)
            self._mtime = self._stat()
            self._dirty = False
        except OSError as exc:
            print(f"[Glyphs] could not save {self.learned_path}: {exc}", flush=True)


def _line_spans(nonempty_row, max_gap=3):
    """Split a row of booleans into (start, end) spans separated by > max_gap empty cells."""
    spans, start, last = [], None, None
    for i, v in enumerate(nonempty_row):
        if v:
            if start is None:
                start = i
            elif i - last > max_gap + 1:
                spans.append((start, last))
                start = i
            last = i
    if start is not None:
        spans.append((start, last))
    return spans


class GlyphReader:
    def __init__(self, dictionary=None):
        self.dict = dictionary or GlyphDictionary()
        self._off_cache = {}                       # region -> last good (dx, dy)
        self._searched = {}                        # region -> tick of the last full offset search
        self._tick = 0

    def _keys(self, masks):
        """{(row, col): key} for every non-empty cell."""
        rr, cc = np.nonzero(masks.any(axis=(2, 3)))
        return {(int(r), int(c)): mask_key(masks[r, c]) for r, c in zip(rr, cc)}

    def _known(self, keys):
        return sum(1 for k in keys.values() if self.dict.get(k) is not None)

    def _search_offset(self, frame, col0, row0, cols, rows, current_score, current):
        """Try every sub-grid offset; return the one where most glyphs are in the dictionary."""
        best, best_score = current, current_score
        for off in OFFSETS:
            if off == current:
                continue
            m, _, _ = cell_masks(frame, col0, row0, cols, rows, *off)
            ne2, dirty2 = clean_cells(m)
            score = self._known(self._keys(m)) * 2 - 3 * int((ne2 & dirty2).sum())
            if score > best_score:
                best, best_score = off, score
        return best

    # ---- text ---------------------------------------------------------------
    @staticmethod
    def line_char(mask):
        """Decoration glyphs (bars, rules) are lines, not letters: '-' / '_' / '|'."""
        rows = mask.sum(axis=1)
        if rows.max() >= LW - 1 and mask.sum() <= 2 * rows.max() + 2:
            return "_" if int(np.argmax(rows)) >= 10 else "-"
        if mask.sum(axis=0).max() >= LH - 1 and mask.sum() <= 2 * LH + 2:
            return "|"
        return None

    def read_rows(self, frame, x, y, w, h, offset=None):
        """Decode the grid-aligned pixel rectangle -> list of row dicts.

        row dict: row, col0, ncols (pixel box = col0*30 + dx*3, row*36 + dy*3), chars (list of
                  str), keys [(col, mask_key)] for glyph cells, unknown (count of glyphs not in
                  the dictionary), off (sub-grid offset used), fg (colour per cell).
        """
        frame = normalise(frame)
        self.dict.maybe_reload()
        col0, row0 = x // CELL_W, y // CELL_H
        cols, rows = max(1, w // CELL_W), max(1, h // CELL_H)
        region = (x, y, w, h)
        dx, dy = offset if offset is not None else self._off_cache.get(region, (0, 0))
        masks, fg, bg = cell_masks(frame, col0, row0, cols, rows, dx, dy)
        keys = self._keys(masks)
        self._tick += 1
        if offset is None:
            n, known = len(keys), self._known(keys)
            # Search only when the cached offset clearly does not fit (most glyphs unknown),
            # and not more than once every 40 reads per region (decoration glyphs such as the
            # noise bar are always "unknown" and must not trigger a search every frame).
            if n and known < 0.7 * n and self._tick - self._searched.get(region, -999) > 40:
                self._searched[region] = self._tick
                ne, dirty = clean_cells(masks)
                score = known * 2 - 3 * int((ne & dirty).sum())
                new = self._search_offset(frame, col0, row0, cols, rows, score, (dx, dy))
                if new != (dx, dy):
                    dx, dy = new
                    masks, fg, bg = cell_masks(frame, col0, row0, cols, rows, dx, dy)
                    keys = self._keys(masks)
                self._off_cache[region] = (dx, dy)
        nonempty = masks.any(axis=(2, 3))
        out = []
        for r in range(rows):
            if not nonempty[r].any():
                continue
            c_first = int(np.argmax(nonempty[r]))
            c_last = cols - 1 - int(np.argmax(nonempty[r][::-1]))
            chars, rkeys, unknown = [], [], 0
            for c in range(c_first, c_last + 1):
                if not nonempty[r, c]:
                    chars.append(" ")
                    continue
                k = keys[(r, c)]
                ch = self.dict.get(k)
                if ch is None:
                    ch = self.line_char(masks[r, c])
                    if ch is None:
                        unknown += 1
                        rkeys.append((c + col0, k))
                        chars.append("?")
                        continue
                rkeys.append((c + col0, k))
                chars.append(ch)
            out.append({"row": row0 + r, "col0": col0 + c_first, "ncols": c_last - c_first + 1,
                        "chars": chars, "keys": rkeys, "unknown": unknown, "off": (dx, dy),
                        "fg": [tuple(int(v) for v in fg[r, c]) for c in range(c_first, c_last + 1)]})
        return out

    @staticmethod
    def row_text(row):
        return " ".join("".join(row["chars"]).split())

    def read_region(self, frame, x, y, w, h):
        """-> (text, n_unknown, rows). Convenience wrapper for tools and tests."""
        rows = self.read_rows(frame, x, y, w, h)
        return "\n".join(self.row_text(r) for r in rows), sum(r["unknown"] for r in rows), rows

    def learn_row(self, row, ocr_line):
        """Pair OCR text with a row's glyph cells; vote only when the counts agree exactly."""
        chars = [ch for ch in ocr_line if not ch.isspace()]
        if len(chars) != len(row["keys"]):
            return 0
        for (c, k), ch in zip(row["keys"], chars):
            self.dict.vote(k, ch)
        self.dict.save()
        return len(chars)

    # ---- map ----------------------------------------------------------------
    def read_map(self, frame, col0=12, row0=4, cols=27, rows=16):
        """The map window the env expects, as list[list[str]] (rows x cols).

        ' ' unexplored, '.' lit floor, a character for any glyph in the dictionary,
        '#' for wall-line glyphs, '?' for an unknown glyph. A glyph whose colour is
        orange / pink gets the existing _alerted / _lusted suffix.
        """
        frame = normalise(frame)
        masks, fg, bg = cell_masks(frame, col0, row0, cols, rows)
        nonempty = masks.any(axis=(2, 3))
        lum = bg.astype(np.int32).sum(axis=2) // 3
        hsv_fg = cv2.cvtColor(fg.reshape(1, -1, 3), cv2.COLOR_BGR2HSV).reshape(rows, cols, 3)
        grid = [[" "] * cols for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                if not nonempty[r, c]:
                    grid[r][c] = "." if lum[r, c] > 25 else " "
                    continue
                m = masks[r, c]
                ch = self.dict.get(mask_key(m))
                if ch is None:
                    full_row = (m.sum(axis=1) >= LW - 1).any()
                    full_col = (m.sum(axis=0) >= LH - 1).any()
                    ch = "#" if (full_row or full_col) else "?"
                if ch.isalpha() or ch.isdigit():   # monsters (letters, and digits such as '3' Slime Girl, '4' Qarinah)
                    hue = float(hsv_fg[r, c, 0])
                    if hsv_fg[r, c, 1] > 100 and hsv_fg[r, c, 2] > 100:
                        if 10 <= hue <= 35:
                            ch += "_alerted"
                        elif 140 <= hue <= 170:
                            ch += "_lusted"
                grid[r][c] = ch
        return grid
