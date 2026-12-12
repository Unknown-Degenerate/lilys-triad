"""Monster Lily SETTINGS screen, read as text at any resolution, and the target the bot enforces.

Target (from the project requirements):
    Controls        Boomer          (vi keys: h j k l / y u b n move the character)
    Numpad 5        Rest
    Auto Pickup     Off
    Mature Content  Original
    Icon Graphics   Off
    SFX Volume, Music Volume   left exactly as they are at startup (never pressed)
    everything else            not touched

How the screen is read (no fixed pixel positions, so 1280x800, 1920x1080 and letterboxed captures all work):
  1. rows of text are found by a horizontal projection of bright pixels in the middle half of the picture;
     the first row is the "SETTINGS" title, the next 11 are the options;
  2. each row is split at its widest horizontal gap into label | value;
  3. both halves are OCR'd (single-line Tesseract) and snapped to the known labels / values;
  4. the cursor row is the one drawn in orange.
The bot then moves the cursor with Up / Down and cycles a value with Right (Left after 12 tries) until it reads the
target: a closed loop, so a missed or doubled key press is corrected on the next read.
"""
import difflib
import re
import shutil
import subprocess

import cv2
import numpy as np

ROWS = ["SFX Volume", "Music Volume", "Brightness", "Language", "Scanlines", "Controls", "Numpad 5",
        "Auto Pickup", "Mature Content", "VSync", "Icon Graphics"]
TARGET = {"Controls": "Boomer", "Numpad 5": "Rest", "Auto Pickup": "Off", "Mature Content": "Original",
          "Icon Graphics": "Off"}
NEVER_TOUCH = {"SFX Volume", "Music Volume"}
# values seen or expected per row (OCR output is snapped to the closest one)
KNOWN_VALUES = {"Controls": ["Boomer", "Zoomer", "Numpad", "Arrows", "Vi", "Modern", "Classic"],
                "Numpad 5": ["Space", "Rest", "Wait", "Search", "Pickup"],
                "Auto Pickup": ["On", "Off"], "Scanlines": ["On", "Off"], "VSync": ["On", "Off"],
                "Icon Graphics": ["On", "Off"],
                "Mature Content": ["Original", "Censored", "Off", "On", "Reduced", "Safe"],
                "Language": ["English", "Japanese", "Chinese", "Spanish", "Portuguese"]}


def _bands(mask, min_h):
    prof = mask.sum(axis=1) > 3
    out, y, h = [], 0, len(prof)
    while y < h:
        if prof[y]:
            s = y
            while y < h and prof[y]:
                y += 1
            if y - s >= min_h:
                out.append((s, y))
        y += 1
    return out


def find_rows(frame):
    """-> (title_band, [(y0, y1, split_x, x_min, x_max), ...]) in frame pixels."""
    h, w = frame.shape[:2]
    bright = frame.max(axis=2) > 110
    mid = bright[:, int(w * 0.25):int(w * 0.75)]
    bands = _bands(mid, max(4, h // 110))
    if len(bands) < 12:
        return None, []
    # the settings rows are evenly spaced; take the longest run of near-equal pitch after the title
    best = None
    for i in range(len(bands) - 11):
        run = bands[i + 1:i + 12]
        pitches = np.diff([b[0] for b in run])
        if len(pitches) and pitches.max() - pitches.min() <= max(4, h // 160):
            best = (bands[i], run)
            break
    if best is None:
        return None, []
    title, run = best
    rows = []
    for y0, y1 in run:
        xs = np.where(bright[y0:y1].any(axis=0))[0]
        xs = xs[(xs > w * 0.15) & (xs < w * 0.85)]
        if len(xs) < 2:
            rows.append((y0, y1, None, 0, 0))
            continue
        # label | value split: the widest gap whose midpoint lies in the middle band of the screen
        gaps = np.diff(xs)
        mids = xs[:-1] + gaps // 2
        cand = np.where((mids > w * 0.35) & (mids < w * 0.68))[0]
        if not len(cand):
            rows.append((y0, y1, None, 0, 0))
            continue
        k = int(cand[np.argmax(gaps[cand])])
        split = int(mids[k])
        # the value ends at the first gap wider than ~4 characters (art drawn to the right is not part of it)
        right = xs[xs > split]
        stop = len(right)
        big = np.where(np.diff(right) > max(30, w // 30))[0]
        if len(big):
            stop = int(big[0]) + 1
        rows.append((y0, y1, split, int(xs.min()), int(right[stop - 1]) if stop else split))
    return title, rows


def _tesseract(img):
    """Single-line OCR. pytesseract when installed, else the tesseract executable; '' if neither exists."""
    try:
        import pytesseract
        return pytesseract.image_to_string(img, config="--psm 7").strip()
    except ImportError:
        pass
    exe = shutil.which("tesseract")
    if not exe:
        return ""
    ok, buf = cv2.imencode(".png", img)
    r = subprocess.run([exe, "stdin", "stdout", "--psm", "7"], input=buf.tobytes(), capture_output=True, timeout=10)
    return r.stdout.decode("utf-8", "replace").strip()


def _prep(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, t = cv2.threshold(g, 100, 255, cv2.THRESH_BINARY_INV)          # dark text on white for Tesseract
    return cv2.copyMakeBorder(t, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _snap(text, choices, cutoff=0.45):
    t = re.sub(r"[^A-Za-z0-9 ]", "", text).strip()
    if not t:
        return None
    if t.isdigit():
        return t
    m = difflib.get_close_matches(t.lower(), [c.lower() for c in choices], n=1, cutoff=cutoff)
    return next((c for c in choices if c.lower() == m[0]), None) if m else None


def read_settings(frame, ocr=_tesseract):
    """-> {"rows": {label: value}, "order": [labels top to bottom], "cursor": label or None, "raw": [...]}"""
    title, rows = find_rows(frame)
    out = {"rows": {}, "order": [], "cursor": None, "raw": []}
    if not rows:
        return out
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([5, 120, 150]), np.array([25, 255, 255])) > 0
    best_orange = 0
    for i, (y0, y1, split, xa, xb) in enumerate(rows):
        pad = max(2, (y1 - y0) // 5)
        ya, yb = max(0, y0 - pad), y1 + pad
        if split is None:
            label, value = ROWS[i], None
        else:
            raw_l = ocr(_prep(frame[ya:yb, max(0, xa - 4):split]))
            raw_v = ocr(_prep(frame[ya:yb, split:xb + 6]))
            label = _snap(raw_l, ROWS) or ROWS[i]                  # position is the fallback for the label
            value = _snap(raw_v, KNOWN_VALUES.get(label, []) + ["On", "Off"]) if label not in NEVER_TOUCH else raw_v
            if value is None and raw_v:
                value = raw_v.strip()
            out["raw"].append((raw_l, raw_v))
        out["rows"][label] = value
        out["order"].append(label)
        n_or = int(orange[y0:y1, xa:xb + 1].sum()) if split is not None else 0
        if n_or > best_orange:
            best_orange, out["cursor"] = n_or, label
    if best_orange < 20:
        out["cursor"] = None
    return out


def wrong_rows(reading, target=TARGET):
    """Labels whose value differs from the target (unreadable values count as wrong)."""
    rows = reading["rows"]
    return [k for k in reading["order"] if k in target and (rows.get(k) or "").lower() != target[k].lower()]


class SettingsFixer:
    """Decides the next key on the SETTINGS screen. Bounded: gives up on a row after max_presses."""

    def __init__(self, target=TARGET, max_presses=24, log=print):
        self.target, self.max_presses, self.log = dict(target), max_presses, log
        self.presses, self.gaveup, self.changed = {}, set(), False

    def next_key(self, reading):
        """-> key name, "WAIT" (screen not readable yet) or None (everything at target)."""
        wrong = [r for r in wrong_rows(reading, self.target) if r not in self.gaveup]
        if not wrong:
            return None
        cur = reading.get("cursor")
        order = reading.get("order") or ROWS
        if cur is None or cur not in order:
            return "WAIT"
        row = wrong[0]
        ci, ri = order.index(cur), order.index(row)
        if ci < ri:
            return "Down"
        if ci > ri:
            return "Up"
        n = self.presses.get(row, 0)
        if n >= self.max_presses:
            self.log(f"[Settings] could not set {row!r} to {self.target[row]!r} (reads {reading['rows'].get(row)!r}); giving up on it")
            self.gaveup.add(row)
            return "WAIT"
        self.presses[row] = n + 1
        self.changed = True
        return "Right" if n < self.max_presses // 2 else "Left"


# --------------------------------------------------------------------------- options file (fast path)
OPTION_KEYS = {"Auto Pickup": ("auto_pickup", False), "Icon Graphics": ("icon_graphics", False)}


def patch_options(path, log=print):
    """Pre-set what is certain in the game's options-fullgame.json before launch, keeping music_volume and
    sfx_volume exactly as they are. Only booleans whose meaning is unambiguous are written here; Controls,
    Numpad 5 and Mature Content are enforced on screen (their stored codes are not documented)."""
    import json
    import os
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    before = dict(data)
    for _, (k, v) in OPTION_KEYS.items():
        data[k] = v
    data["full_screen"] = True
    if data != before:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        log(f"[Settings] options file patched (sfx={data.get('sfx_volume')} music={data.get('music_volume')} kept)")
    return True
