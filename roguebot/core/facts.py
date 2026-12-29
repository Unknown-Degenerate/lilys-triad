"""Game-independent facts the three tiers reason about, plus path finding on the map.

Every game env exposes .facts() -> Facts (RogueEnv builds them from a Frame, the Monster Lily env from its
parsed 27x16 window). The heuristic tiers, the shaping rewards and the encounter tracker only use Facts.
"""
from collections import deque
from dataclasses import dataclass, field

DIRS = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0), "NW": (-1, -1), "NE": (1, -1), "SW": (-1, 1), "SE": (1, 1)}
DIR_OF = {v: k for k, v in DIRS.items()}


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass
class Facts:
    player: tuple = None
    monsters: list = field(default_factory=list)   # [(x, y, name, alerted)]
    items: list = field(default_factory=list)      # [(x, y)]
    stairs: list = field(default_factory=list)     # [(x, y)] going down
    specials: list = field(default_factory=list)   # [(x, y)] altars, fountains, shrines ...
    passable: set = field(default_factory=set)     # known cells one can walk on
    unknown: set = field(default_factory=set)      # cells not seen yet (inside the window)
    width: int = 0
    height: int = 0
    hp: int = 1
    max_hp: int = 1
    depth: int = 1
    level: int = 1
    floor_steps: int = 0
    inv_count: int = 0
    threat: float = 0.0          # worst expected hit / current HP of a nearby monster, 0..1+
    danger: float = 0.0          # learned death rate of the nearest monster's encounter type (encounters.py)
    prompt: bool = False
    special_pending: bool = False   # a game-specific objective is open (Monster Lily: altar demand)
    locked: bool = False            # the way down needs something first
    equipment: dict = None
    screen_type: str = None         # interface state, including menus and prompts
    screen_hash: str = None         # current screen, not merely the last known map

    @property
    def hp_frac(self):
        return self.hp / max(1, self.max_hp)

    def nearest(self, pts):
        if self.player is None or not pts:
            return None
        return min(pts, key=lambda p: cheb(self.player, p[:2]))[:2]

    def dist(self, pt):
        return None if pt is None or self.player is None else cheb(self.player, pt[:2])

    @property
    def adjacent(self):
        return [m for m in self.monsters if self.player and cheb(self.player, m[:2]) == 1]

    @property
    def near(self):
        return [m for m in self.monsters if self.player and cheb(self.player, m[:2]) <= 6]

    @property
    def threatened(self):
        return any(m[3] for m in self.adjacent) or (bool(self.adjacent) and self.hp_frac < 0.5)

    def frontier(self):
        """Known passable cells next to unknown ones: where exploring continues."""
        out = []
        for x, y in self.passable:
            if any((x + dx, y + dy) in self.unknown for dx, dy in DIRS.values()):
                out.append((x, y))
        return out


def bfs_step(f: Facts, goals, avoid=(), max_nodes=4000):
    """First direction name of a shortest 8-way path from the player to any goal cell (goals may be impassable,
    e.g. a monster: the path ends next to it). None when unreachable. Bounded by max_nodes."""
    if f.player is None or not goals:
        return None
    goals = {tuple(g[:2]) for g in goals}
    avoid = {tuple(a[:2]) for a in avoid}
    start = tuple(f.player)
    if start in goals:
        return None
    prev = {start: None}
    q = deque([start])
    n = 0
    while q and n < max_nodes:
        cur = q.popleft()
        n += 1
        for name, (dx, dy) in DIRS.items():
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in prev:
                continue
            if nxt in goals:
                prev[nxt] = cur
                node = nxt
                while prev[node] != start and prev[node] is not None:
                    node = prev[node]
                return DIR_OF[(node[0] - start[0], node[1] - start[1])]
            if nxt in f.passable and nxt not in avoid:
                prev[nxt] = cur
                q.append(nxt)
    return None


def flee_step(f: Facts):
    """Direction that maximises the distance to the nearest monster (None if nothing is better)."""
    if f.player is None or not f.monsters:
        return None
    best, best_d = None, min(cheb(f.player, m[:2]) for m in f.monsters)
    for name, (dx, dy) in DIRS.items():
        p = (f.player[0] + dx, f.player[1] + dy)
        if p not in f.passable:
            continue
        d = min(cheb(p, m[:2]) for m in f.monsters)
        if d > best_d:
            best, best_d = name, d
    return best


def facts_from_frame(frame, profile, floor_steps=0, memory=None):
    """Facts from a games.base.Frame (terminal or graphical adapter). memory: optional dict of extra known cells."""
    g = profile.get("glyphs", {})
    walls = set(g.get("wall", "#|-")) | {"#"} if profile.get("kind") == "graphical" else set(g.get("wall", "#|-"))
    f = Facts(player=frame.player, hp=frame.hud.get("hp", 1), max_hp=frame.hud.get("max_hp", frame.hud.get("hp", 1)),
              depth=frame.hud.get("depth", 1), level=frame.hud.get("level", 1), floor_steps=floor_steps,
              prompt=frame.status == "PROMPT", screen_type=frame.status, screen_hash=frame.signature)
    f.height = len(frame.grid)
    f.width = max((len(r) for r in frame.grid), default=0)
    floor_chars = set(g.get("floor", ".")) | set(g.get("door", "+")) | set(g.get("stairs_down", ">")) | \
        set(g.get("stairs_up", "<")) | set(g.get("items", ""))
    for y, row in enumerate(frame.grid):
        for x, ch in enumerate(row):
            if ch == " ":
                f.unknown.add((x, y))
            elif ch in walls:
                continue
            elif ch in floor_chars or ch == "@" or ch.isalpha() or ch == "*" or ch == ">":
                f.passable.add((x, y))
    if memory:
        f.passable |= memory.get("passable", set())
        f.unknown -= f.passable
    f.monsters = [(x, y, str(ch), True) for x, y, ch in frame.monsters]
    f.items = [(x, y) for x, y, _ in frame.items]
    f.stairs = list(frame.stairs)
    return f


def facts_from_monsterlily(wrapper):
    """Facts from the Monster Lily gym wrapper (its 27x16 window of glyph cells)."""
    from . import features as F
    grid = wrapper._grid or []
    sc = F.scan(grid)
    e, st = wrapper.env, wrapper.last_state or {}
    ui = st.get("ui") or {}
    legend = st.get("enemy_legend") or {}
    equipment = getattr(e, "equipped_score", None)
    parser = getattr(e, "parser", None)
    f = Facts(player=sc["player"], hp=ui.get("hp", 30), max_hp=ui.get("max_hp", 30),
              depth=getattr(e, "best_floor", ui.get("floor", 1)), level=ui.get("level", 1),
              floor_steps=getattr(e, "floor_steps", 0), inv_count=getattr(e, "inv_count", 0),
              equipment=dict(equipment) if equipment is not None else None,
              screen_type=st.get("screen_type"), screen_hash=getattr(parser, "last_frame_hash", None),
              threat=float(getattr(wrapper, "near_threat", 0.0)),
              special_pending=bool(F.offering_pending(e)), locked=bool(getattr(e, "stairs_locked", False)),
              prompt=st.get("screen_type") not in (None, "GAMEPLAY"))
    f.height, f.width = len(grid), max((len(r) for r in grid), default=0)
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            p = F.PLANES[F.plane_of(cell)]
            if p == "unexplored":
                f.unknown.add((x, y))
            elif p not in ("wall", "unknown"):
                f.passable.add((x, y))
    for x, y, alerted in sc["monsters"]:
        glyph = F.split_glyph(grid[y][x])[0]
        f.monsters.append((x, y, legend.get(glyph, glyph), bool(alerted)))
    f.items = list(sc["items"])
    f.stairs = list(sc["stairs"])
    f.specials = list(sc["altars"]) + list(sc["fountains"])
    return f
