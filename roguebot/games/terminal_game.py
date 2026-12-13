"""Adapter for console roguelikes (rogue, nethack, other console games): pty + emulated screen + profile rules."""
import os
import re
import time

from .base import DEAD, MENU, PLAYING, PROMPT, UNKNOWN, VICTORY, Frame, GameAdapter, screen_hash
from .profiles import resolve_executable
from .terminal import TerminalSession

NAMED = {"Return", "Escape", "space", "Tab", "BackSpace", "Up", "Down", "Left", "Right", "Home", "End", "KP_5"}


def split_keys(k):
    """'20s' -> ['2', '0', 's']; 'Return' -> ['Return']; 'ctrl+x' -> ['ctrl+x']; 'bot\\r' -> b, o, t, Return."""
    if not k:
        return []
    if k in NAMED or "+" in k[1:] or (k.startswith("KP_") and len(k) <= 5):
        return [k]
    return ["Return" if c in "\r\n" else c for c in k]


class TerminalGame(GameAdapter):
    def __init__(self, profile, game_dir=None, cmd=None, cwd=None, log=print):
        super().__init__(profile, game_dir, log)
        self.cmd, self.cwd = cmd, cwd
        self.session = None
        cols, rows = profile.get("size", [80, 24])
        self.cols, self.rows = int(cols), int(rows)
        self._hud_rx = {k: re.compile(v) for k, v in profile.get("hud", {}).items()}
        g = profile.get("glyphs", {})
        self.items = set(g.get("items", ""))
        self.walls = set(g.get("wall", ""))
        self.down = set(g.get("stairs_down", ">"))
        self.player_glyphs = set(profile.get("player_glyphs", ["@"]))
        self.sidebar = profile.get("sidebar_cols")
        self.key_quiet = float(os.environ.get("TERM_QUIET", "0.03"))
        self.key_first = float(os.environ.get("TERM_FIRST", "0.3"))

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.stop()
        if self.cmd is None:
            self.cmd, self.cwd = resolve_executable(self.profile, self.game_dir)
        env = dict(os.environ)
        env.update({k: str(v) for k, v in self.profile.get("env", {}).items()})
        self.session = TerminalSession(self.cmd, cwd=self.cwd, env=env, cols=self.cols, rows=self.rows,
                                       log=self.log).start()
        self.started_at = time.time()
        self.session.wait_quiet(0.3, 3.0)
        return self

    def stop(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def alive(self):
        return self.session is not None and self.session.alive()

    # ------------------------------------------------------------------ input
    def press(self, key):
        if self.session is None:
            return False
        from roguebot.platform.input import key_bytes
        ok = True
        for k in split_keys(key):
            before = self.session.bytes_in
            try:
                ok &= self.session.write(key_bytes(k))
            except KeyError:
                ok = False
            # wait for the redraw that answers this key (some keys draw nothing: bounded by key_first)
            self.session.wait_quiet(self.key_quiet, 1.0, since_bytes=before, first=self.key_first)
        return ok

    def act(self, action):
        key = self.profile.get("keys", {}).get(action)
        return self.press(key) if key else False

    # ------------------------------------------------------------------ perception
    def _map_rows(self, rows):
        skip = {r % len(rows) for r in self.profile.get("message_rows", [])} | \
               {r % len(rows) for r in self.profile.get("status_rows", [])}
        out, index = [], []
        for i, r in enumerate(rows):
            if i in skip:
                continue
            if self.sidebar:
                a, b = self.sidebar
                r = " " * (b - a) + r[b:]
            out.append(r)
            index.append(i)
        return out, index

    def observe(self):
        if self.session is None:
            return Frame(status=UNKNOWN)
        rows, (cx, cy) = self.session.snapshot()
        text = "\n".join(rows)
        f = Frame(text=text, signature=screen_hash(rows))
        f.messages = [rows[r % len(rows)].strip() for r in self.profile.get("message_rows", []) if rows[r % len(rows)].strip()]
        status_text = "\n".join(rows[r % len(rows)] for r in self.profile.get("status_rows", [])) or text
        for k, rx in self._hud_rx.items():
            m = rx.search(status_text) or rx.search(text)
            if m:
                vals = [int(g) for g in m.groups() if g and g.isdigit()]
                if k == "hp" and len(vals) >= 2:
                    f.hud["hp"], f.hud["max_hp"] = vals[0], vals[1]
                elif vals:
                    f.hud[k] = vals[0]
        grid, index = self._map_rows(rows)
        f.grid = grid
        # player: the cursor usually sits on it (nethack, rogue); otherwise the first player glyph
        if cy in index and 0 <= cx < len(rows[cy]) and rows[cy][cx] in self.player_glyphs:
            f.player = (cx, index.index(cy))
        else:
            for y, r in enumerate(grid):
                for ch in self.player_glyphs:
                    x = r.find(ch)
                    if x >= 0:
                        f.player = (x, y)
                        break
                if f.player:
                    break
        for y, r in enumerate(grid):
            for x, ch in enumerate(r):
                if f.player == (x, y):
                    continue
                if ch.isalpha() and ch.isascii():
                    # letters inside words are text, not monsters: need a non-letter on both sides
                    left = r[x - 1] if x > 0 else " "
                    right = r[x + 1] if x + 1 < len(r) else " "
                    if not (left.isalpha() or right.isalpha()):
                        f.monsters.append((x, y, ch))
                elif ch in self.items:
                    f.items.append((x, y, ch))
                if ch in self.down:
                    f.stairs.append((x, y))
        outcome = self.classify_text(text)
        if outcome:
            f.status = outcome
        elif not self.alive():
            code = self.session.proc.poll() if self.session.proc is not None else None
            raise RuntimeError(f"{self.cmd!r} exited ({code}): {text.strip()[-800:]}")
        elif self.prompt_key(text, starting=f.player is None):
            f.status = PROMPT
        elif f.player is not None:
            f.status = PLAYING
        else:
            f.status = MENU
        return f
