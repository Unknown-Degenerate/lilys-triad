"""Brogue CE SDL uses 100 x 34 cells, including its sidebar and message rows."""
import os
import time
import subprocess
import cv2
import numpy as np


def client_rect(xid):
    """Translate the SDL client origin to the screen once, excluding Openbox decorations."""
    from Xlib.display import Display
    display = Display()
    try:
        window = display.create_resource_object("window", xid)
        geo = window.get_geometry()
        origin = display.screen().root.translate_coords(window, 0, 0)
        return origin.x, origin.y, geo.width, geo.height
    finally:
        display.close()


def wait_client(game):
    """Find the actual SDL child, never the launch script or desktop."""
    ctl = getattr(game.keys, "ctl", None)
    if ctl is None:
        return
    title = game.profile.get("window_title", "").lower() if isinstance(game.profile, dict) else "brogue"
    until = time.monotonic() + 20
    listing = ""
    while time.monotonic() < until and game.alive():
        try:
            listing = ctl._run(["wmctrl", "-lpG"], timeout=2).stdout
            for row in listing.splitlines():
                fields = row.split(None, 8)
                if len(fields) != 9 or (title and title not in fields[8].lower()):
                    continue
                pid = int(fields[2])
                if pid <= 0 or os.getpgid(pid) != game.proc.pid:
                    continue
                xid = int(fields[0], 16)
                x, y, w, h = client_rect(xid)
                if w < 320 or h < 200 or x < 0 or y < 0:
                    continue
                ctl.set_target_pid(pid)
                ctl.window_id = str(xid)
                game.client = (x, y, w, h)
                game.log(f"[Window] pid={pid} client={game.client}")
                return
        except (ProcessLookupError, subprocess.SubprocessError, ValueError, KeyError):
            pass
        time.sleep(.25)
    if game.alive():
        raise RuntimeError(f"No usable {title} game window in 20s. X11 windows: {listing[-500:]}")


def select_player(scores, previous=None, delta=None):
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    pos = int(x), int(y)
    score = float(scores[y, x])
    runner = float(np.partition(scores.ravel(), -2)[-2])
    if score >= .72 and score - runner >= .035:
        return pos, score
    # A weaker unique match can track an established position after a move.
    # Never use proximity to select a runner-up or invent a position.
    if previous is not None and delta is not None:
        target = previous[0] + delta[0], previous[1] + delta[1]
        if pos in (previous, target) and score >= .65 and score - runner >= .08:
            return pos, score
    return None, score


def read_board(frame, previous=None, delta=None, template=None):
    """Resample with the renderer's integer cell boundaries. Never count the HUD as a player."""
    h, w = frame.shape[:2]
    cw, ch = w // 100, h // 34
    if cw < 5 or ch < 6:
        raise ValueError(f"Unexpected Brogue client size {w}x{h}")
    # Older captures include the bottom Openbox border and lose the top HUD row.
    # Recover only this measured layout, using the map glyph as a fallback.
    clipped = ((w, h) == (1382, 863) and
               frame[843:848].mean() > 75 and frame[848:].mean() < 15)
    if clipped:
        frame = cv2.copyMakeBorder(frame[:-20, :-1], 20, 0, 1, 0, cv2.BORDER_CONSTANT)
    def axis(size, count, step):
        edges = np.arange(count + 1) * size // count
        return (edges[:-1,None] + (np.arange(step) + .5) * np.diff(edges)[:,None] / step - .5).astype('f').ravel()
    mx, my = np.meshgrid(axis(w,100,cw), axis(h,34,ch))
    board = cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    ref = gray[:ch,:cw]
    region = board[3*ch:32*ch,21*cw:]
    refs = []
    if ref.std() >= 9 and not clipped:
        refs.append(ref)
    if (w,h) == (1382,863):
        # Binary shape descriptor from the supplied map cell, 14 x 25.
        rows = [0,0,0,0,0,0,1008,1560,1032,2060,6628,6948,4900,4644,4644,
                4644,4972,6648,6144,3072,1568,992,0,0,0]
        mask = (np.array(rows)[:,None] >> np.arange(13,-1,-1)) & 1
        ref = cv2.resize((mask * 255).astype(np.uint8), (cw,ch), interpolation=cv2.INTER_AREA)
        if clipped or previous is not None:
            refs.append(ref)
    if template is not None and template.shape == (ch,cw) and template.std() >= 9:
        refs.append(template)
    if not refs:
        return region, None, 0.
    padded = cv2.copyMakeBorder(gray[3*ch:32*ch,21*cw:],1,1,1,1,cv2.BORDER_REPLICATE)
    scores = np.maximum.reduce([cv2.matchTemplate(padded,t,cv2.TM_CCOEFF_NORMED) for t in refs])
    by_cell = cv2.dilate(scores, np.ones((3,3),np.uint8))[1::ch,1::cw]
    pos, score = select_player(by_cell, previous, delta)
    return region, pos, score
