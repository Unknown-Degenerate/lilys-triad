"""Single switch for every debug image the workers write into logs/.

Images are ON by default. Turn them off with either:
    python train.py --no-images
    LOG_IMAGES=0 docker compose up        (also accepts false / no / off)

Only images are affected: game logs, learned_*.json, models and tensorboard
are written as before.
"""
import os

import cv2

_OFF = ("0", "false", "no", "off")


def log_dir():
    """Where workers write logs (game log, feedback/learned files, debug images).

    /app/logs inside Docker; set LOG_DIR to put them somewhere else (watch.py uses a temp dir).
    """
    return os.environ.get("LOG_DIR", "/app/logs")


def images_enabled():
    return os.environ.get("LOG_IMAGES", "1").strip().lower() not in _OFF


def save_image(path, image):
    """cv2.imwrite() that does nothing when LOG_IMAGES is off. Returns True if written."""
    if not images_enabled():
        return False
    return bool(cv2.imwrite(path, image))
