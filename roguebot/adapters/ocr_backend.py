"""OCR backends for the fallback path (text the exact glyph reader cannot decode).

  OCR_BACKEND=auto       (default) EasyOCR on the GPU when torch+CUDA+easyocr are present,
                         otherwise Tesseract
  OCR_BACKEND=easyocr    EasyOCR, GPU if available else its CPU mode
  OCR_BACKEND=tesseract  always Tesseract (CPU; Tesseract has no GPU support at all)

Whatever the backend, results are memoised on the pixel content of the crop, so an
unchanged HUD region is never read twice.
"""
import hashlib
import os
import time

import cv2
import numpy as np

OCR_TIMEOUT = 6


def _prep(roi_bgr, scale):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if cv2.mean(thresh)[0] > 127:
        thresh = cv2.bitwise_not(thresh)
    return thresh


class TesseractOCR:
    name = "tesseract (CPU)"

    def __init__(self):
        import pytesseract
        self._pt = pytesseract

    def read(self, roi_bgr, psm=6, scale=2):
        try:
            return self._pt.image_to_string(
                _prep(roi_bgr, scale), config=f"--oem 3 --psm {psm}", timeout=OCR_TIMEOUT
            ).strip()
        except Exception as exc:
            print(f"[OCR Error] {exc}")
            return ""


class EasyOCRBackend:
    """EasyOCR (CRAFT detector + CRNN recogniser, PyTorch). Runs on CUDA when available."""

    def __init__(self, want_gpu=True):
        import easyocr
        import torch
        self.cuda = bool(want_gpu and torch.cuda.is_available())
        self.reader = easyocr.Reader(["en"], gpu=self.cuda, verbose=False)
        self.name = f"easyocr ({'GPU ' + torch.cuda.get_device_name(0) if self.cuda else 'CPU'})"
        # first call pays for CUDA context + cudnn autotune; do it now, not inside a game step
        self.reader.readtext(np.zeros((48, 160), np.uint8), detail=0)

    def read(self, roi_bgr, psm=6, scale=2):
        try:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            if cv2.mean(gray)[0] > 127:                      # light background -> dark text
                gray = cv2.bitwise_not(gray)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            res = self.reader.readtext(gray, detail=1, paragraph=False, batch_size=8)
        except Exception as exc:
            print(f"[OCR Error] {exc}")
            return ""
        items = []
        for box, text, conf in res:
            if conf < 0.20 or not text.strip():
                continue
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(xs), text.strip()))
        if not items:
            return ""
        items.sort()
        lines, cur, cur_y, cur_h = [], [], None, 1
        for y, h, x, t in items:                              # group boxes into text lines
            if cur and abs(y - cur_y) > 0.6 * max(cur_h, h):
                lines.append(cur)
                cur = []
            if not cur:
                cur_y, cur_h = y, h
            cur.append((x, t))
        lines.append(cur)
        return "\n".join(" ".join(t for _, t in sorted(line)) for line in lines)


class CachedOCR:
    def __init__(self, backend, max_entries=1024):
        self.backend, self.name = backend, backend.name
        self._memo, self._max = {}, max_entries
        self.calls = self.hits = 0
        self.seconds = 0.0

    def read(self, roi_bgr, psm=6, scale=2):
        key = (hashlib.md5(np.ascontiguousarray(roi_bgr).tobytes()).digest(), roi_bgr.shape, psm, scale)
        if key in self._memo:
            self.hits += 1
            return self._memo[key]
        self.calls += 1
        t0 = time.time()
        text = self.backend.read(roi_bgr, psm, scale)
        self.seconds += time.time() - t0
        if len(self._memo) >= self._max:
            self._memo.clear()
        self._memo[key] = text
        return text


_shared = None


def get_ocr():
    """One backend per process (each SubprocVecEnv worker loads its own)."""
    global _shared
    if _shared is not None:
        return _shared
    pref = os.environ.get("OCR_BACKEND", "auto").lower()
    backend, why = None, ""
    if pref in ("auto", "easyocr"):
        try:
            backend = EasyOCRBackend(want_gpu=True)
            if pref == "auto" and not backend.cuda:
                why = "no CUDA device visible to torch; using Tesseract instead"
                backend = None
        except Exception as exc:
            why = f"EasyOCR unavailable ({exc.__class__.__name__}: {exc})"
            backend = None
    if backend is None:
        backend = TesseractOCR()
    _shared = CachedOCR(backend)
    print(f"[OCR] backend: {_shared.name}" + (f"  ({why})" if why else ""), flush=True)
    return _shared
