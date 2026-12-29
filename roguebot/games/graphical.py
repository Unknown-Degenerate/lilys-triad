"""Adapter for roguelikes with a graphical window (Cogmind, Caves of Qud, Rogue Elements ...).

Nothing about the art is hard-coded. The bot learns it while playing:

  * cell size: from the profile ("cell": [w, h]) or estimated from the periodicity of edges in the picture;
  * glyph ids: every cell becomes a small binary shape (8x8) + quantised colour -> a stable id;
  * the player ('@' or a smiley, the rule of thumb): candidates are cells that look like a rendered '@' / smiley,
    confirmed by motion: the id that moves by exactly the step that was just sent is the player;
  * walls: ids the player bumps into without moving; floor: ids the player has stood on;
    monsters: ids that move on their own; items: ids that vanish when the player picks up on them.
The ontology is saved per game variant (data/<variant>/glyphs.json), so a modded game with new art is learned
from scratch while the unmodded game keeps what it knows.

Death / victory / prompts are found with OCR on the whole window every few steps (profile regexes).
"""
import json
import tempfile
import os
import time

import cv2
import numpy as np

from roguebot.platform import process
from roguebot.platform.capture import ScreenGrabber
from roguebot.platform.input import make_keys

from .base import DEAD, MENU, PLAYING, PROMPT, UNKNOWN, VICTORY, Frame, GameAdapter
from .profiles import MOVES, resolve_executable


def estimate_cell(gray, lo=6, hi=48):
    """Cell (w, h) and origin (x0, y0) from the autocorrelation of edge profiles."""
    edges = cv2.Canny(gray, 50, 150) > 0

    def period(profile):
        p = profile.astype(np.float32) - profile.mean()
        if not p.any():
            return None
        ac = np.correlate(p, p, "full")[len(p) - 1:]
        ac /= ac[0] + 1e-6
        k = lo + int(np.argmax(ac[lo:hi + 1]))
        return k if ac[k] > 0.15 else None

    cw, ch = period(edges.sum(axis=0)), period(edges.sum(axis=1))
    if not cw or not ch:
        return None

    def phase(profile, k):
        return int(np.argmax([profile[i::k].sum() for i in range(k)]))

    return cw, ch, phase(edges.sum(axis=0), cw), phase(edges.sum(axis=1), ch)


def _templates(cw, ch):
    """Rendered '@' and a smiley face at cell size: priors for the player."""
    out = []
    for kind in ("@", "smiley"):
        img = np.zeros((ch * 4, cw * 4), np.uint8)
        if kind == "@":
            cv2.putText(img, "@", (int(cw * 0.3), int(ch * 3.2)), cv2.FONT_HERSHEY_SIMPLEX, ch / 9.0, 255, max(1, ch // 6))
        else:
            c = (cw * 2, ch * 2)
            r = int(min(cw, ch) * 1.7)
            cv2.circle(img, c, r, 255, max(1, ch // 6))
            cv2.circle(img, (c[0] - r // 3, c[1] - r // 3), max(1, r // 6), 255, -1)
            cv2.circle(img, (c[0] + r // 3, c[1] - r // 3), max(1, r // 6), 255, -1)
            cv2.ellipse(img, (c[0], c[1] + r // 5), (r // 2, r // 3), 0, 10, 170, 255, max(1, ch // 6))
        out.append(cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA) > 64)
    return out


class GlyphOntology:
    """id -> counters; classes are derived from them. Persisted as JSON."""

    def __init__(self, path=None):
        self.path, self.c = path, {}
        if path and os.path.exists(path):
            try:
                self.c = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.c = {}

    def bump(self, gid, key, n=1):
        d = self.c.setdefault(gid, {})
        d[key] = d.get(key, 0) + n

    def get(self, gid, key):
        return self.c.get(gid, {}).get(key, 0)

    def kind(self, gid):
        if gid == " ":
            return "unknown"
        d = self.c.get(gid, {})
        if d.get("player", 0) >= 3 and d.get("player", 0) >= d.get("moved", 0):
            return "player"
        if d.get("moved", 0) >= 2:
            return "monster"
        if d.get("vanished_pickup", 0) >= 1:
            return "item"
        if d.get("descended", 0) >= 1:
            return "stairs"
        if d.get("blocked", 0) >= 2 and not d.get("stood", 0):
            return "wall"
        if d.get("stood", 0):
            return "floor"
        return "other"

    def player_id(self):
        best = max(self.c.items(), key=lambda kv: kv[1].get("player", 0) - kv[1].get("moved", 0), default=(None, {}))
        return best[0] if best[1].get("player", 0) >= 3 else None

    def save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.c, f)
        os.replace(tmp, self.path)


KIND_CHAR = {"player": "@", "monster": "M", "item": "*", "stairs": ">", "wall": "#", "floor": ".",
             "other": "?", "unknown": " "}


class GraphicalGame(GameAdapter):
    def __init__(self, profile, game_dir=None, data_dir=None, log=print):
        super().__init__(profile, game_dir, log)
        self.brogue = profile["name"] == "brogue"
        self.client = None
        self.cmd = None
        self.output = None
        self.proc = None
        self.keys = make_keys("graphical", title=profile.get("window_title", ""))
        self.grabber = ScreenGrabber(self.keys)
        self.cell = tuple(profile["cell"]) + (0, 0) if profile.get("cell") else None
        self.ont = GlyphOntology(os.path.join(data_dir, "glyphs.json") if data_dir else None)
        self.prev_ids, self.prev_player, self.last_action = None, None, None
        self.text, self.text_at, self.steps = "", 0.0, 0
        self.ocr_every = int(os.environ.get("GFX_OCR_EVERY", "12"))
        self._tmpl = None

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.stop()
        cmd, cwd = (self.cmd, self.game_dir) if self.cmd else resolve_executable(self.profile, self.game_dir)
        self.prev_ids = self.prev_player = self.last_action = None
        self.brogue_ref = None
        self.text, self.text_at, self.steps = "", 0, 0
        self.output = tempfile.TemporaryFile()
        self.log(f"[Graphical runtime-check-2] launching {cmd!r} in {cwd}")
        env = dict(os.environ, **self.profile.get("env", {}))
        if self.profile["name"] == "adom" and cwd:
            from .adom_runtime import game_env
            game_env(cwd, env, cmd[0] if cmd else None)
        self.proc = process.launch(cmd, cwd=cwd, env=env,
                                   output=self.output)
        self.keys.bind(self.proc.pid, self.profile.get("window_title") or None)
        self.started_at = time.time()
        until = time.monotonic() + float(os.environ.get("GFX_BOOT_WAIT", "8"))
        while time.monotonic() < until:
            self.check_process()
            time.sleep(.1)
        self.check_process()
        if self.brogue or (os.name == "posix" and os.environ.get("ROGUEBOT_DOCKER") == "1"):
            from .brogue import wait_client
            self.client = None
            wait_client(self)
        return self

    def stop(self):
        process.stop(self.proc)
        self.proc = None
        if self.output is not None:
            self.output.close()
            self.output = None
        self.ont.save()

    def alive(self):
        return process.alive(self.proc)

    def press(self, key):
        if not key:
            return False
        ok = self.keys.press(key)
        time.sleep(float(os.environ.get("GFX_SETTLE", "0.12")))
        return ok

    def act(self, action):
        self.last_action = action
        key = self.profile.get("keys", {}).get(action)
        return self.press(key) if key else False

    # ------------------------------------------------------------------ perception
    def _ids(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.cell is None:
            est = estimate_cell(gray)
            if est is None:
                return None, None
            self.cell = est
            self.log(f"[Graphical] cell size {est[0]}x{est[1]} px, origin {est[2]},{est[3]}")
        cw, ch, x0, y0 = self.cell
        H, W = gray.shape
        cols, rows = (W - x0) // cw, (H - y0) // ch
        sub = gray[y0:y0 + rows * ch, x0:x0 + cols * cw].reshape(rows, ch, cols, cw).transpose(0, 2, 1, 3)
        col = frame[y0:y0 + rows * ch, x0:x0 + cols * cw].reshape(rows, ch, cols, cw, 3).transpose(0, 2, 1, 3, 4)
        bg = np.median(sub.reshape(rows, cols, -1), axis=2)
        mask = sub > (bg[:, :, None, None] + 40)
        ids, shapes = [], {}
        for r in range(rows):
            row = []
            for c in range(cols):
                m = mask[r, c]
                if m.sum() < 2:
                    row.append(" ")
                    continue
                small = cv2.resize(m.astype(np.uint8) * 255, (8, 8), interpolation=cv2.INTER_AREA) > 64
                fg = col[r, c][m].mean(axis=0) // 64
                gid = f"{np.packbits(small).tobytes().hex()}{int(fg[0])}{int(fg[1])}{int(fg[2])}"
                row.append(gid)
                shapes[gid] = small
            ids.append(row)
        return ids, shapes

    def _player_prior(self, shapes):
        if self._tmpl is None and self.cell:
            self._tmpl = _templates(self.cell[0], self.cell[1])
        best, score = None, 0.0
        for gid, s in shapes.items():
            for t in self._tmpl or []:
                sc = (s == t).mean()
                if sc > score:
                    best, score = gid, sc
        return best if score >= 0.8 else None

    def _learn(self, ids, shapes, detected=None):
        """Update the ontology from what the last action did."""
        pid = self.ont.player_id() or self._player_prior(shapes)
        pos = [(x, y) for y, r in enumerate(ids) for x, g in enumerate(r) if g == pid] if pid else []
        player = pos[0] if len(pos) == 1 else None
        if self.brogue:
            player = detected
            if player:
                ids[player[1]][player[0]] = "brogue-player"
                self.ont.bump("brogue-player", "player", 3)
        a, prev = self.last_action, self.prev_ids
        if prev and ids and len(prev) == len(ids) and len(prev[0]) == len(ids[0]):
            moved = {}
            for y, r in enumerate(ids):
                for x, g in enumerate(r):
                    if g != " " and g != prev[y][x]:
                        moved[g] = moved.get(g, 0) + 1
            if a in MOVES:
                dx, dy = MOVES[a]
                # motion test: which id is now one step away (in the sent direction) from where it was?
                for y, r in enumerate(prev):
                    for x, g in enumerate(r):
                        ny, nx = y + dy, x + dx
                        if g != " " and 0 <= ny < len(ids) and 0 <= nx < len(r) and ids[ny][nx] == g and ids[y][x] != g:
                            self.ont.bump(g, "player")
                if player and self.prev_player == player:
                    nx, ny = player[0] + dx, player[1] + dy
                    if 0 <= ny < len(ids) and 0 <= nx < len(ids[0]):
                        self.ont.bump(ids[ny][nx], "blocked")
            for g in moved:
                if g != pid and a not in MOVES:
                    self.ont.bump(g, "moved")
            if a == "DESCEND" and self.prev_player:
                px, py = self.prev_player
                self.ont.bump(prev[py][px], "descended")
        if player and self.prev_player and player != self.prev_player and self.prev_player[1] < len(ids) and self.prev_player[0] < len(ids[0]):
            px, py = self.prev_player
            self.ont.bump(ids[py][px], "stood")                 # the tile it left is uncovered now
        self.prev_ids, self.prev_player = ids, player
        return player

    def _ocr(self, frame):
        from roguebot.adapters.settings_ocr import _tesseract
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, t = cv2.threshold(g, 100, 255, cv2.THRESH_BINARY_INV)
        try:
            import pytesseract
            return pytesseract.image_to_string(t, config="--psm 11")
        except ImportError:
            return _tesseract(t)

    def check_process(self):
        if not self.alive():
            self.output.seek(max(0, os.fstat(self.output.fileno()).st_size - 1500))
            detail = self.output.read().decode(errors="replace").strip()
            if self.profile["name"] == "adom" and "steam.sh" in detail:
                raise RuntimeError("ADOM requested a Steam client. Use a standalone build or native Steam session. " + detail)
            raise RuntimeError(f"game exited ({self.proc.returncode}): {detail or 'no stdout/stderr'}")

    def observe(self):
        self.check_process()
        frame = self.grabber.grab()
        self.check_process()
        self.steps += 1
        if self.client and not self.brogue:
            x,y,w,h = self.client
            frame = frame[y:y+h,x:x+w]
        if self.brogue:
            from .brogue import read_board
            delta = MOVES.get(self.last_action, (0,0) if self.last_action == "WAIT" else None)
            for attempt in range(3):
                if attempt:
                    time.sleep(.15)
                    self.check_process()
                    frame = self.grabber.grab()
                if self.client:
                    x, y, w, h = self.client
                    frame = frame[y:y+h, x:x+w]
                board, detected, score = read_board(frame, self.prev_player, delta,
                                                     getattr(self, "brogue_ref", None))
                if detected is not None:
                    break
            cw, ch = board.shape[1] // 79, board.shape[0] // 29
            self.cell = cw, ch, 0, 0
            if detected is not None and score >= .72 and getattr(self, "brogue_ref", None) is None:
                x,y = detected
                self.brogue_ref = cv2.cvtColor(board[y*ch:(y+1)*ch,x*cw:(x+1)*cw], cv2.COLOR_BGR2GRAY)
            if self.steps <= 10 or detected is None:
                self.log(f"[Brogue] action={self.last_action} prev={self.prev_player} "
                         f"player={detected} match={score:.3f} samples={attempt+1}")
            ids, shapes = self._ids(board)
        else:
            ids, shapes = self._ids(frame)
        f = Frame(image=frame)
        if ids is None:
            f.text = self._ocr(frame)
            f.status = self.classify_text(f.text) or (PROMPT if self.prompt_key(f.text, starting=True) else UNKNOWN)
            return f
        player = self._learn(ids, shapes, detected if self.brogue else None)
        f.grid = ["".join(KIND_CHAR.get(self.ont.kind(g), "?") for g in r) for r in ids]
        f.extra["ids"] = ids
        f.player = player
        for y, r in enumerate(ids):
            for x, g in enumerate(r):
                k = self.ont.kind(g)
                if k == "monster":
                    f.monsters.append((x, y, g[:6]))
                elif k == "item":
                    f.items.append((x, y, g[:6]))
                elif k == "stairs":
                    f.stairs.append((x, y))
        import hashlib
        f.signature = hashlib.blake2b("".join("".join(r) for r in ids).encode(), digest_size=8).hexdigest()
        if player is None or self.steps == 1 or self.steps - self.text_at >= self.ocr_every:
            self.text, self.text_at = self._ocr(frame), self.steps
        f.text = self.text
        outcome = self.classify_text(self.text)
        if outcome:
            f.status = outcome
        elif self.prompt_key(self.text, starting=player is None):
            f.status = PROMPT
        else:
            f.status = PLAYING if player else MENU

        if self.steps % 200 == 0:
            self.ont.save()
        return f
