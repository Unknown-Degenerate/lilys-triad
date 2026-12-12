"""Turn the parsed 27x16 map window into things a policy (or a manager) can use.

Pure python/numpy: no game, no OpenCV, so it is unit-testable and shared by the gym wrapper
(observation planes) and the hierarchy (distances to stairs / items / altars / monsters).
"""
import numpy as np

MAP_H, MAP_W = 16, 27

# one plane per kind of thing, so the network never has to treat glyph codes as ordered numbers
PLANES = ["unexplored", "wall", "floor", "player", "stairs", "altar", "fountain", "item_pile",
          "item_symbol", "door", "unknown", "monster", "monster_alerted", "monster_lusted", "other", "altar_ring"]
N_PLANES = len(PLANES)
_P = {n: i for i, n in enumerate(PLANES)}

ITEM_SYMBOLS = set("!*$=\u25c6\u25cf\u2709\u00f7\u00f6")   # + Life Seed, Love Note, Steel Egg, stone      # \u25c6 is the crystal             # "?" is handled separately: scroll icon or unreadable glyph
ALTAR = {"_", "\\"}
ALTAR_RING = "\ue000"               # the ornament drawn on the 8 tiles around an altar (private-use code point)
FOUNTAIN = {"f", "{"}                # 'f' is a fountain, not a monster letter
TERRAIN_LETTERS = {"f"}


def split_glyph(cell):
    """'s_alerted' -> ('s', 'alerted'); 'a' -> ('a', '')."""
    for tag in ("alerted", "lusted"):
        if cell.endswith("_" + tag):
            return cell[: -len(tag) - 1], tag
    return cell, ""


def plane_of(cell):
    ch, tag = split_glyph(cell)
    if ch == " ":
        return _P["unexplored"]
    if ch == "#":
        return _P["wall"]
    if ch == ".":
        return _P["floor"]
    if ch == "@":
        return _P["player"]
    if ch == ">":
        return _P["stairs"]
    if ch in ALTAR:
        return _P["altar"]
    if ch == ALTAR_RING:
        return _P["altar_ring"]
    if ch in FOUNTAIN:
        return _P["fountain"]
    if ch == "%":
        return _P["item_pile"]
    if ch in ITEM_SYMBOLS:
        return _P["item_symbol"]
    if ch == "+":
        return _P["door"]
    if ch == "?":
        return _P["unknown"]
    if (ch.isalpha() or ch.isdigit()) and ch not in TERRAIN_LETTERS:
        return _P["monster_alerted"] if tag == "alerted" else _P["monster_lusted"] if tag == "lusted" else _P["monster"]
    return _P["other"]


def map_planes(grid):
    """list[list[str]] (<=16 x <=27) -> float32 (N_PLANES, 16, 27) of 0/1."""
    out = np.zeros((N_PLANES, MAP_H, MAP_W), np.float32)
    out[_P["unexplored"]] = 1.0
    for y in range(min(len(grid or []), MAP_H)):
        row = grid[y]
        for x in range(min(len(row), MAP_W)):
            p = plane_of(row[x])
            out[_P["unexplored"], y, x] = 0.0
            out[p, y, x] = 1.0
            if row[x] == "?":                      # a scroll icon and an unreadable glyph look alike
                out[_P["item_symbol"], y, x] = 1.0
    return out


def scan(grid):
    """Positions of what matters, in window coordinates.

    -> dict(player=(x, y) | None, stairs=[...], items=[...], altars=[...], fountains=[...],
            monsters=[(x, y, alerted)], known=int)
    """
    res = {"player": None, "stairs": [], "items": [], "altars": [], "fountains": [], "monsters": [], "known": 0,
           "zone_monsters": [], "player_in_zone": False, "player_on_altar": False}
    ring = set()
    for y, row in enumerate(grid or []):
        for x, cell in enumerate(row):
            if cell != " ":
                res["known"] += 1
            p = plane_of(cell)
            if p == _P["player"]:
                res["player"] = (x, y)
            elif p == _P["stairs"]:
                res["stairs"].append((x, y))
            elif p in (_P["item_pile"], _P["item_symbol"]):
                res["items"].append((x, y))
            elif p == _P["altar"]:
                res["altars"].append((x, y))
            elif p == _P["altar_ring"]:
                ring.add((x, y))
            elif p == _P["fountain"]:
                res["fountains"].append((x, y))
            elif p in (_P["monster"], _P["monster_alerted"], _P["monster_lusted"]):
                res["monsters"].append((x, y, p == _P["monster_alerted"]))
    _altar_zone(res, ring)
    return res


_NEIGHBOURS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def _altar_zone(res, ring):
    """An altar is a tile surrounded by 8 ornaments. When something stands on the tile (the player, a monster) the
    tile itself is hidden, so the centre is deduced from the ring: a non-ring cell with at least 5 ring
    neighbours. A death demand counts a kill on the centre or on any of the 8 connected tiles."""
    centres = set(res["altars"])
    for cx, cy in {(x + dx, y + dy) for x, y in ring for dx, dy in _NEIGHBOURS} - ring:
        if sum((cx + dx, cy + dy) in ring for dx, dy in _NEIGHBOURS) >= 5:
            centres.add((cx, cy))
    res["altars"] = sorted(centres)
    zone = {(cx + dx, cy + dy) for cx, cy in centres for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    res["zone_monsters"] = [m for m in res["monsters"] if (m[0], m[1]) in zone]
    res["player_in_zone"] = res["player"] in zone
    res["player_on_altar"] = res["player"] in centres


def offering_pending(env):
    """An altar demand the player can meet now: a death, or urine with the bladder ready."""
    need = getattr(env, "altar_requirement", None)
    if getattr(env, "altar_done", False):
        return False
    return need == "death" or (need == "urine" and getattr(env, "bladder_ready", False))


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev(a, b):
    """Moves needed with 8-way movement."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def nearest(player, points):
    """Chebyshev (8-way) to the nearest of points, or None."""
    if player is None or not points:
        return None
    return min(chebyshev(player, (p[0], p[1])) for p in points)
