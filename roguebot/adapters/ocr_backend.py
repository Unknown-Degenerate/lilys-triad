"""OCR backends for the fallback path (text the exact glyph reader cannot decode).

  OCR_BACKEND=tesserocr  (default) persistent in-process CPU recognition
  OCR_BACKEND=auto       EasyOCR on the GPU when torch+CUDA+easyocr are present,
                         otherwise Tesseract
  OCR_BACKEND=easyocr    EasyOCR, GPU if available else its CPU mode
  OCR_BACKEND=tesseract  always Tesseract (CPU; Tesseract has no GPU support at all)

Whatever the backend, results are memoised on the pixel content of the crop, so a
recently used unchanged HUD region reuses its result.
"""
from collections import OrderedDict
import hashlib
import os
import time

import cv2
import numpy as np

OCR_TIMEOUT = 6


def _prep(roi_bgr, scale):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if cv2.mean(thresh)[0] > 127:
        thresh = cv2.bitwise_not(thresh)
    return thresh


class ResidentOCR:
    """One English Tesseract engine per worker, reused across regions."""
    name = "tesserocr (resident CPU)"

    def __init__(self):
        from pathlib import Path
        from tesserocr import PyTessBaseAPI
        paths = [Path(os.environ["TESSDATA_PREFIX"])] if os.getenv("TESSDATA_PREFIX") else []
        paths += sorted(Path("/usr/share/tesseract-ocr").glob("*/tessdata"), reverse=True)
        directory = next((p for p in paths if (p / "eng.traineddata").is_file()), None)
        self.api = PyTessBaseAPI(lang="eng", **({"path": str(directory)} if directory else {}))
        self.api.SetVariable("classify_enable_learning", "0")

    def read(self, roi_bgr, psm=6, scale=2):
        pixels = _prep(roi_bgr, scale) if roi_bgr.ndim == 3 else roi_bgr
        pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
        h, w = pixels.shape
        raw = pixels.tobytes()
        try:
            self.api.SetPageSegMode(int(psm))
            self.api.SetImageBytes(raw, w, h, 1, w)
            if not self.api.Recognize(timeout=1000 * OCR_TIMEOUT):
                raise RuntimeError("recognition timed out")
            return self.api.GetUTF8Text().strip()
        finally:
            self.api.Clear()


class TesseractOCR:
    name = "tesseract (CPU)"

    def __init__(self):
        import pytesseract
        self._pt = pytesseract

    def read(self, roi_bgr, psm=6, scale=2):
        try:
            return self._pt.image_to_string(
                (_prep(roi_bgr, scale) if roi_bgr.ndim == 3 else roi_bgr), config=f"--oem 3 --psm {psm}", timeout=OCR_TIMEOUT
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
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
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
        self._memo, self._max = OrderedDict(), max_entries
        self.calls = self.hits = 0
        self.seconds = 0.0

    def read(self, roi_bgr, psm=6, scale=2):
        key = (hashlib.blake2b(np.ascontiguousarray(roi_bgr), digest_size=16).digest(), roi_bgr.dtype.str, roi_bgr.shape, psm, scale)
        if key in self._memo:
            self.hits += 1
            self._memo.move_to_end(key)
            return self._memo[key]
        self.calls += 1
        t0 = time.perf_counter()
        try:
            text = self.backend.read(roi_bgr, psm, scale)
        except RuntimeError as exc:
            print(f"[OCR] {exc}", flush=True)
            return ""  # failed attempts must not poison the cache
        finally:
            self.seconds += time.perf_counter() - t0
        if len(self._memo) >= self._max:
            self._memo.popitem(last=False)
        self._memo[key] = text
        return text


_shared = _shared_pid = None


def get_ocr():
    """One backend per process (each SubprocVecEnv worker loads its own)."""
    global _shared, _shared_pid
    if _shared is not None and _shared_pid == os.getpid():
        return _shared
    pref = os.environ.get("OCR_BACKEND", "tesserocr").lower()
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
    if backend is None and pref != "tesseract":
        try:
            backend = ResidentOCR()
        except (ImportError, OSError, RuntimeError) as exc:
            why = f"resident OCR unavailable ({exc})"
    if backend is None:
        backend = TesseractOCR()
    _shared_pid = os.getpid()
    _shared = CachedOCR(backend)
    print(f"[OCR] backend: {_shared.name}" + (f"  ({why})" if why else ""), flush=True)
    return _shared
