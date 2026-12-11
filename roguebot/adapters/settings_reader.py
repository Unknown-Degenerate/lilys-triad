"""Reads the Monster Lily SETTINGS screen without OCR.

Calibrated on 1080p captures. Rows are 36px apart starting at y=255.
The target configuration equals the game's defaults except for two rows:
    Numpad 5      -> "Rest"  (default "Space")
    Icon Graphics -> "Off"   (default "On")
Those two rows are read by the width of their value text; every other row is
compared against a reference mask of the default screen
(assets/settings_default_values.png).
"""
import os
import cv2
import numpy as np

ROW_NAMES = ["SFX Volume", "Music Volume", "Brightness", "Language", "Scanlines",
             "Controls", "Numpad 5", "Auto Pickup", "Mature Content", "VSync",
             "Icon Graphics"]
N_ROWS = len(ROW_NAMES)
ROW_TOP0, ROW_PITCH = 255, 36
VAL_X0, VAL_X1 = 1100, 1540
LABEL_X0, LABEL_X1 = 560, 1100

# Value-text widths (px, 1080p) of the TARGET values.
WIDTH_TARGETS = {6: 108,    # "Rest"   ("Space" is 138)
                 10: 78}    # "Off"    ("On" is 48)
WIDTH_TOL = 12
MATCH_MAX_DIFF = 0.15       # fraction of reference pixels that may differ

_REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "assets", "settings_default_values.png")
_ref_mask = cv2.imread(_REF_PATH, cv2.IMREAD_GRAYSCALE) if os.path.exists(_REF_PATH) else None


def _row_band(i):
    y0 = ROW_TOP0 + ROW_PITCH * i - 2
    return y0, y0 + 32


def read_settings(frame):
    """-> {"cursor": row index or None, "wrong": [row indices not at target]}"""
    if frame.shape[1] != 1920 or frame.shape[0] != 1080:
        frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    v = frame.max(axis=2)
    text = v > 110

    # Cursor row: centroid of the orange label pixels.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([5, 150, 150]), np.array([22, 255, 255]))
    ys, _ = np.nonzero(orange[:, LABEL_X0:LABEL_X1])
    cursor = None
    if len(ys) > 100:
        cursor = int(round((float(np.median(ys)) - 268.0) / ROW_PITCH))
        cursor = max(0, min(N_ROWS - 1, cursor))

    wrong = []
    for i in range(N_ROWS):
        y0, y1 = _row_band(i)
        band = text[y0:y1, VAL_X0:VAL_X1]
        if i in WIDTH_TARGETS:
            xs = np.where(band.any(axis=0))[0]
            width = int(xs.max() - xs.min() + 1) if len(xs) else 0
            if abs(width - WIDTH_TARGETS[i]) > WIDTH_TOL:
                wrong.append(i)
        elif _ref_mask is not None:
            ry0 = y0 - 253
            ref = _ref_mask[ry0:ry0 + (y1 - y0), :] > 0
            if ref.shape != band.shape:
                continue
            diff = np.logical_xor(ref, band).sum() / max(1, ref.sum())
            if diff > MATCH_MAX_DIFF:
                wrong.append(i)
    return {"cursor": cursor, "wrong": wrong}
