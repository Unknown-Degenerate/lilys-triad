"""Manually taught screens.

Screens the classifier does not know come out as UNKNOWN. Save one of those frames
(logs/feedback/unknown_*.png) with tools/label_screen.py and the parser will recognise
it from then on, with the action you chose: wait, or press a key.

A screen is recognised by the layout of its bright pixels in the left half of the
frame (where the menu/dialog text lives; the right-hand throne portrait is ignored),
so it keeps working if dynamic text such as the top score changes a little.
"""
import base64
import json
import os
import time

import cv2
import numpy as np

SIG_W, SIG_H = 120, 135          # left half at 1/8 scale
MATCH_IOU = 0.80


def signature(frame):
    """Bit-mask (SIG_H x SIG_W bool) of the bright pixels in the left half, text rows only."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame[: int(0.85 * h), : int(0.5 * w)], cv2.COLOR_BGR2GRAY)
    mask = (gray > 50).astype(np.float32)
    small = cv2.resize(mask, (SIG_W, SIG_H), interpolation=cv2.INTER_AREA)
    return small > 0.12


def pack(mask):
    return base64.b64encode(np.packbits(mask.astype(np.uint8)).tobytes()).decode()


def unpack(text):
    bits = np.unpackbits(np.frombuffer(base64.b64decode(text), dtype=np.uint8))
    return bits[: SIG_W * SIG_H].reshape(SIG_H, SIG_W).astype(bool)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum()) / float(union)


class ScreenLabels:
    def __init__(self, path=None):
        self.path = path or os.environ.get("SCREEN_LABELS", "screen_labels.json")
        self._mtime = None
        self._checked = 0.0
        self.entries = []
        self._reload()

    def _reload(self):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            self.entries, self._mtime = [], None
            return
        if m == self._mtime:
            return
        try:
            raw = json.load(open(self.path, encoding="utf-8")).get("screens", [])
            self.entries = [dict(e, _sig=unpack(e["signature"])) for e in raw]
            self._mtime = m
            print(f"[Labels] loaded {len(self.entries)} taught screen(s) from {self.path}", flush=True)
        except Exception as exc:
            print(f"[Labels] could not read {self.path}: {exc}", flush=True)

    def match(self, frame):
        """-> {"label", "action", "iou"} for the best taught screen, or None."""
        now = time.time()
        if now - self._checked > 5.0:          # picks up labels added while training runs
            self._checked = now
            self._reload()
        if not self.entries:
            return None
        sig = signature(frame)
        best = max(self.entries, key=lambda e: iou(sig, e["_sig"]))
        score = iou(sig, best["_sig"])
        if score >= best.get("min_iou", MATCH_IOU):
            return {"label": best["label"], "action": best.get("action", "wait"), "iou": round(score, 3)}
        return None
