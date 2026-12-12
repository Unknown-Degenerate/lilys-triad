"""Screenshots as BGR numpy arrays (OpenCV order), Windows and Linux.

Linux: the whole X display the game runs on (each Docker worker has its own Xvfb display, the game is full screen).
Windows: the client area of the game window (found by WindowsKeys), or the primary monitor when the game is
full screen. mss is used on both systems.
"""
import os

import numpy as np

from . import IS_WINDOWS


class ScreenGrabber:
    def __init__(self, keys=None, monitor=1, window_only=None):
        self.keys = keys                     # WindowsKeys: gives the window rectangle
        self.monitor = monitor
        self.window_only = IS_WINDOWS if window_only is None else window_only
        self._sct = None
        self._display = None

    def _mss(self):
        disp = os.environ.get("DISPLAY")
        if self._sct is None or disp != self._display:   # mss binds to the X display it was created on
            import mss
            self._sct = mss.mss()
            self._display = disp
        return self._sct

    def region(self):
        if IS_WINDOWS and self.window_only and self.keys is not None and hasattr(self.keys, "window_rect"):
            r = self.keys.window_rect()
            if r and r[2] > 0 and r[3] > 0:
                return {"left": r[0], "top": r[1], "width": r[2], "height": r[3]}
        mons = self._mss().monitors
        return mons[self.monitor] if len(mons) > self.monitor else mons[0]

    def grab(self):
        shot = self._mss().grab(self.region())
        return np.asarray(shot)[:, :, :3].copy()          # BGRA -> BGR
