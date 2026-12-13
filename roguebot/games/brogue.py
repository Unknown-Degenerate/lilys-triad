"""Brogue CE SDL uses 100 x 34 cells, including its sidebar and message rows."""
import os
import time
import subprocess
import cv2
import numpy as np


def wait_client(game):
    """Find the actual SDL child, never the launch script or desktop."""
    ctl = getattr(game.keys, "ctl", None)
    if ctl is None:
        return
    until = time.monotonic() + 20
    listing = ""
    while time.monotonic() < until and game.alive():
        try:
            listing = ctl._run(["wmctrl", "-lpG"], timeout=2).stdout
            for row in listing.splitlines():
                fields = row.split(None, 8)
                if len(fields) != 9 or "brogue" not in fields[8].lower():
                    continue
                pid = int(fields[2])
                if pid <= 0 or os.getpgid(pid) != game.proc.pid:
                    continue
                xid = int(fields[0], 16)
                raw = ctl._run(["xdotool", "getwindowgeometry", "--shell", str(xid)], timeout=2)
                dims = dict(line.split("=", 1) for line in raw.stdout.splitlines() if "=" in line)
                x, y, w, h = [int(dims[k]) for k in ("X", "Y", "WIDTH", "HEIGHT")]
                if w < 600 or h < 238 or x < 0 or y < 0:
                    continue
                ctl.set_target_pid(pid)
                ctl.window_id = str(xid)
                game.client = (x, y, w, h)
                game.log(f"[Brogue] SDL pid={pid} client={game.client}")
                return
        except (ProcessLookupError, subprocess.SubprocessError, ValueError, KeyError):
            pass
        time.sleep(.25)
    if game.alive():
        raise RuntimeError(f"No usable Brogue SDL window in 20s. X11 windows: {listing[-500:]}")


def read_board(frame):
    """Resample with the renderer's integer cell boundaries. Never count the HUD as a player."""
    h, w = frame.shape[:2]
    cw, ch = w // 100, h // 34
    if cw < 5 or ch < 6:
        raise ValueError(f"Unexpected Brogue client size {w}x{h}")
    def axis(size, count, step):
        edges = np.arange(count + 1) * size // count
        return (edges[:-1,None] + (np.arange(step) + .5) * np.diff(edges)[:,None] / step - .5).astype('f').ravel()
    mx, my = np.meshgrid(axis(w,100,cw), axis(h,34,ch))
    board = cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    ref = gray[:ch,:cw]
    region = board[3*ch:32*ch,21*cw:]
    if ref.std() < 9:
        return region, None, 0.
    # Allow a one-pixel phase shift when the window is not a multiple of 100 x 34.
    scores = cv2.matchTemplate(cv2.copyMakeBorder(gray[3*ch:,21*cw:],1,1,1,1,cv2.BORDER_REPLICATE),
                               ref, cv2.TM_CCOEFF_NORMED)
    by_cell = cv2.dilate(scores, np.ones((3,3),np.uint8))[1:29*ch:ch,1:79*cw:cw]
    y,x = np.unravel_index(by_cell.argmax(), by_cell.shape)
    score = float(by_cell[y,x])
    by_cell[y,x] = -1
    pos = (int(x), int(y)) if score >= .72 and score - by_cell.max() >= .035 else None
    return region, pos, score
