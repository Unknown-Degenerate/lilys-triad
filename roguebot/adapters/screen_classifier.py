"""Cheap, OCR-free classifier for the static menu screens of Monster Lily.

Calibrated on 1920x1080 captures. Everything is expressed as fractions of the
frame so small resolution changes keep working. Returns None when the frame is
not one of the known static screens, so the caller can fall back to OCR.
"""
import cv2
import numpy as np

MENU_ITEMS = ["Continue", "New Game", "Settings", "Scores", "Credit", "Exit"]


def _find_frame(mask, min_row_frac):
    """Find a rectangular outline in a binary mask -> (x0, y0, x1, y1) or None."""
    h, w = mask.shape[:2]
    rows = np.where(mask.sum(axis=1) / 255.0 > min_row_frac * w)[0]
    if len(rows) < 2:
        return None
    y0, y1 = int(rows.min()), int(rows.max())
    if y1 - y0 < 0.10 * h:
        return None
    band = mask[y0:y1 + 1]
    cols = np.where(band.sum(axis=0) / 255.0 > 0.5 * (y1 - y0))[0]
    if len(cols) < 2:
        return None
    return int(cols.min()), y0, int(cols.max()), y1


def pink_frame_box(frame, min_row_frac=0.25):
    """Bounding box of a dusty-pink (BGR ~127,113,168) rectangular outline, or None.

    min_row_frac: a frame edge must be at least this fraction of the screen wide. The pink HP bar at the
    top-left is the same colour and a full bar is ~16% wide: with the old 0.15 it joined the search and,
    at full HP, hid every dialog below it (a prayer dialog was classified as plain gameplay).
    """
    k = 3 if frame.shape[1] == 1920 and frame.shape[0] == 1080 else 1
    small = frame[1::3, 1::3] if k == 3 else frame        # the game is 3x nearest-neighbour pixel art
    pink = cv2.inRange(small, np.array([105, 90, 145]), np.array([150, 135, 190]))
    box = _find_frame(pink, min_row_frac)
    return tuple(v * k for v in box) if box else None


def classify_static(frame):
    """At 1920x1080 the game is a 3x nearest-neighbour upscale of 640x360, so the colour
    masks are computed on the logical image (9x fewer pixels, identical result) with the
    pixel-count thresholds scaled to match."""
    if frame.shape[1] == 1920 and frame.shape[0] == 1080:
        return _classify_static(frame[1::3, 1::3], 1.0 / 9.0)
    return _classify_static(frame, 1.0)


def _classify_static(frame, a):
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    orange = cv2.inRange(hsv, np.array([5, 150, 150]), np.array([22, 255, 255]))
    oy, ox = np.nonzero(orange)
    n_orange = len(oy)

    # 1. Main menu: dusty-pink rectangular frame on the left (BGR ~ 127,113,168).
    pink = cv2.inRange(frame, np.array([105, 90, 145]), np.array([150, 135, 190]))
    box = _find_frame(pink, 0.15)
    if box:
        x0, y0, x1, y1 = box
        fw, fh = (x1 - x0) / w, (y1 - y0) / h
        if x0 < 0.5 * w and 0.12 < fw < 0.30 and fh > 0.30:
            idx = None
            sel = (ox >= x0) & (ox <= x1) & (oy >= y0) & (oy <= y1)
            if sel.sum() > 100 * a:
                # Frame-relative so it works at any scale: first item sits at
                # ~14.6% of the frame height, pitch ~14.2% (measured at 1080p).
                rel = (float(np.median(oy[sel])) - y0) / float(y1 - y0)
                idx = int(round((rel - 0.146) / 0.1423))
                idx = max(0, min(len(MENU_ITEMS) - 1, idx))
            return {"screen_type": "MAIN_MENU", "menu_index": idx}

    # 2. "Overwrite last save?" dialog: red rectangular frame.
    red = cv2.inRange(hsv, np.array([0, 170, 150]), np.array([6, 255, 255])) | \
          cv2.inRange(hsv, np.array([172, 170, 150]), np.array([179, 255, 255]))
    rbox = _find_frame(red, 0.20)
    if rbox:
        x0, y0, x1, y1 = rbox
        if x0 < 0.5 * w and 0.15 < (x1 - x0) / w < 0.45 and 0.08 < (y1 - y0) / h < 0.40:
            return {"screen_type": "OVERWRITE_SAVE"}

    # 3. Settings: the highlighted row is orange across label AND value, so it
    #    spans a wide x-range (main menu / dialogs only highlight short words).
    if n_orange > 1500 * a:
        span = (ox.max() - ox.min()) / w
        rows = (oy.max() - oy.min()) / h          # one highlighted text row (~3% of the height); a crowd of
        if span > 0.25 and rows < 0.10 and float(np.median(oy)) < 0.7 * h:   # alerted orange monsters is not
            return {"screen_type": "SETTINGS"}

    # 4. "Press Any Key": small pale-pink title text on the left, no orange.
    left = hsv[:, : int(0.5 * w)]
    title = cv2.inRange(left, np.array([160, 20, 150]), np.array([179, 140, 255]))
    ty, tx = np.nonzero(title)
    if n_orange == 0 and 1500 * a < len(ty) < 9000 * a:
        bw, bh = (tx.max() - tx.min()) / w, (ty.max() - ty.min()) / h
        if 0.10 < bw < 0.30 and bh < 0.05 and 0.15 < ty.min() / h < 0.5:
            return {"screen_type": "PRESS_ANY_KEY"}

    # 5. Intro / loading text: only dim grey text in the middle of a black frame.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bright = gray > 50
    nb = int(bright.sum())
    sat = int(((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60)).sum())
    if n_orange == 0 and sat < 200 * a:
        if nb < 50 * a:
            return {"screen_type": "BLANK"}
        by, bx = np.nonzero(bright)
        if (0.15 * w < bx.min() and bx.max() < 0.85 * w
                and 0.30 * h < by.min() and by.max() < 0.70 * h):
            return {"screen_type": "INTRO"}

    # 6. "Loading / Generating world...": plain text in the left half only, no pink title
    #    (that is Press Any Key), no orange. The throne portrait on the right is ignored.
    if n_orange == 0:
        left_g = gray[: int(0.85 * h), : int(0.5 * w)]
        ly, lx = np.nonzero(left_g > 50)
        if 300 * a < len(ly) < 15000 * a:
            if (0.12 * w < lx.min() and lx.max() < 0.50 * w
                    and 0.25 * h < ly.min() and ly.max() < 0.48 * h):
                return {"screen_type": "LOADING"}

    return None


def yes_no_prompt(frame):
    """Detect the bottom "<question>? Yes or No" dialog -> {"box": (x0, y0, x1, y1)} or None.

    The HP bar in the top-left corner has the same pink as the dialog border, which
    defeats pink_frame_box() on gameplay frames, so only the lower part of the
    screen is searched. Two narrow orange hotkey letters (Y, N) must sit inside.
    """
    h, w = frame.shape[:2]
    y_off = int(0.55 * h)
    low = frame[y_off:]
    hsv_low = cv2.cvtColor(low, cv2.COLOR_BGR2HSV)
    pink = cv2.inRange(low, np.array([105, 90, 145]), np.array([150, 135, 190]))
    red = cv2.inRange(hsv_low, np.array([0, 170, 120]), np.array([6, 255, 255])) | \
          cv2.inRange(hsv_low, np.array([172, 170, 120]), np.array([179, 255, 255]))    # danger prompts ("noise")
    box = _find_frame(pink, 0.15) or _find_frame(red, 0.15)
    if not box:
        return None
    x0, y0, x1, y1 = box
    y0, y1 = y0 + y_off, y1 + y_off
    if not (0.25 < (x1 - x0) / w < 0.80 and 0.08 < (y1 - y0) / h < 0.35):
        return None
    hsv = cv2.cvtColor(frame[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([5, 150, 150]), np.array([22, 255, 255]))
    cols = np.where(orange.any(axis=0))[0]
    if len(cols) < 10:
        return None
    groups = np.split(cols, np.where(np.diff(cols) > 40)[0] + 1)
    if len(groups) != 2 or any(g[-1] - g[0] > 0.04 * w for g in groups):
        return None
    return {"box": (x0, y0, x1, y1)}
