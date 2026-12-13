"""What every game adapter returns and accepts."""
import hashlib
import os
import re
import time
from dataclasses import dataclass, field

PLAYING, DEAD, VICTORY, MENU, PROMPT, LOADING, UNKNOWN = "PLAYING", "DEAD", "VICTORY", "MENU", "PROMPT", "LOADING", "UNKNOWN"


class GameStartupError(RuntimeError):
    """No valid initial gameplay observation was obtained."""


@dataclass
class Frame:
    """One look at the game, the same for every adapter."""
    status: str = UNKNOWN
    grid: list = field(default_factory=list)     # map rows (str), map area only; '' when unknown
    player: tuple = None                         # (x, y) in grid coordinates
    hud: dict = field(default_factory=dict)      # hp, max_hp, depth, level, gold, turn (what the game shows)
    messages: list = field(default_factory=list)
    text: str = ""                               # all text on screen (for patterns)
    monsters: list = field(default_factory=list) # [(x, y, glyph)]
    items: list = field(default_factory=list)    # [(x, y, glyph)]
    stairs: list = field(default_factory=list)   # [(x, y)]
    signature: str = ""                          # hash of what is on screen (loop detection)
    image: object = None                         # BGR screenshot for graphical games
    extra: dict = field(default_factory=dict)


def screen_hash(rows):
    return hashlib.blake2b("\n".join(rows).encode("utf-8", "replace"), digest_size=8).hexdigest()


def game_signature(folder, max_files=4000):
    """Fingerprint of a game install: names, sizes and mtimes of its files. A mod changes it, so knowledge and
    encounter statistics are kept per signature (an unmodded game and its modded copy are different 'variants')."""
    h = hashlib.blake2b(digest_size=10)
    if not folder or not os.path.isdir(folder):
        return "nofolder"
    n = 0
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        rel = os.path.relpath(root, folder)
        if any(part.lower() in ("saves", "save", "logs", "log", "cache", "screenshots") for part in rel.split(os.sep)):
            continue
        for f in sorted(files):
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            h.update(f"{rel}/{f}:{st.st_size}:{int(st.st_mtime)}".encode())
            n += 1
            if n >= max_files:
                return h.hexdigest()
    return h.hexdigest()


class GameAdapter:
    """Interface. Concrete adapters: TerminalGame, GraphicalGame, MonsterLilyGame."""

    def __init__(self, profile, game_dir=None, log=print):
        self.profile, self.game_dir, self.log = profile, game_dir, log
        self.death_rx = [re.compile(p) for p in profile.get("death", [])]
        self.victory_rx = [re.compile(p, re.I) for p in profile.get("victory", [])]
        self.prompt_rx = [(re.compile(p), k) for p, k in profile.get("prompts", [])]
        self.startup_rx = [(re.compile(p), k) for p, k in profile.get("startup", [])]
        self.started_at = 0.0

    # lifecycle
    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    def alive(self):
        return True

    # perception / action
    def observe(self) -> Frame:
        raise NotImplementedError

    def act(self, action):
        """Canonical action name (profiles.ACTIONS). Returns False when the game has no key for it."""
        raise NotImplementedError

    def press(self, key):
        raise NotImplementedError

    def available_actions(self):
        from .profiles import ACTIONS
        keys = self.profile.get("keys", {})
        return [a for a in ACTIONS if keys.get(a)]

    # shared helpers
    def classify_text(self, text):
        if any(rx.search(text) for rx in self.victory_rx):
            return VICTORY
        if any(rx.search(text) for rx in self.death_rx):
            return DEAD
        return None

    def prompt_key(self, text, starting=False):
        rules = (self.startup_rx if starting else []) + self.prompt_rx
        for rx, key in rules:
            if rx.search(text):
                return key
        return None

    def variant(self):
        """Signature of the installed game (mods change it)."""
        return game_signature(self.game_dir) if self.game_dir else self.profile["name"]

    def uptime(self):
        return time.time() - self.started_at if self.started_at else 0.0
