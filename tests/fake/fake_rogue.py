"""A tiny terminal roguelike used by the tests: ANSI output, raw keyboard, vi-keys.

Floors are random rooms; 'k' kobolds chase the player; '>' goes down; reaching depth WIN_DEPTH prints a victory
text; HP 0 prints a death text. Seeded by argv[1] for repeatable tests. A 'loop trap' floor (argv[2] == 'trap')
has no stairs reachable so the loop guard has something to do.
"""
import os
import random
import sys
import termios
import tty

W, H = 60, 18
WIN_DEPTH = int(os.environ.get("FAKE_WIN_DEPTH", "3"))
CHASE = 999 if os.environ.get("FAKE_AGGRO") == "1" else 8          # FAKE_AGGRO=1: kobolds chase from anywhere
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
KEYS = {"h": (-1, 0), "j": (0, 1), "k": (0, -1), "l": (1, 0), "y": (-1, -1), "u": (1, -1), "b": (-1, 1), "n": (1, 1)}


def out(s):
    sys.stdout.write(s)
    sys.stdout.flush()


def new_floor():
    grid = [["#"] * W for _ in range(H)]
    x0, y0 = rng.randint(2, 8), rng.randint(2, 4)
    for y in range(y0, H - 2):
        for x in range(x0, W - 3):
            grid[y][x] = "."
    floor = [(x, y) for y in range(H) for x in range(W) if grid[y][x] == "."]
    p = rng.choice(floor)
    s = rng.choice([c for c in floor if abs(c[0] - p[0]) + abs(c[1] - p[1]) > 15])
    grid[s[1]][s[0]] = ">"
    mons = [list(rng.choice(floor)) + [3] for _ in range(rng.randint(1, 3))]
    items = [rng.choice(floor) for _ in range(2)]
    return grid, list(p), mons, items


def draw(grid, p, mons, items, depth, hp, msg):
    rows = [list(r) for r in grid]
    for it in items:
        rows[it[1]][it[0]] = "!"
    for m in mons:
        rows[m[1]][m[0]] = "k"
    rows[p[1]][p[0]] = "@"
    buf = "\x1b[H\x1b[2J" + msg.ljust(W)[:W] + "\r\n"
    buf += "\r\n".join("".join(r) for r in rows)
    buf += f"\r\nDlvl:{depth} HP:{hp}(12) $:0 T:0"
    buf += f"\x1b[{p[1] + 2};{p[0] + 1}H"
    out(buf)


def main():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setraw(fd)
    try:
        depth, hp, msg = 1, 12, "Welcome! --More--"
        grid, p, mons, items = new_floor()
        draw(grid, p, mons, items, depth, hp, msg)
        while True:
            ch = os.read(fd, 1).decode(errors="ignore")
            if msg.endswith("--More--"):
                msg = ""
                draw(grid, p, mons, items, depth, hp, msg)
                continue
            msg = ""
            if ch in KEYS:
                dx, dy = KEYS[ch]
                nx, ny = p[0] + dx, p[1] + dy
                target = next((m for m in mons if m[0] == nx and m[1] == ny), None)
                if target:
                    target[2] -= 2
                    msg = "You hit the kobold."
                    if target[2] <= 0:
                        mons.remove(target)
                        msg = "You kill the kobold!"
                elif grid[ny][nx] != "#":
                    p = [nx, ny]
            elif ch == ">" and grid[p[1]][p[0]] == ">":
                depth += 1
                if depth >= WIN_DEPTH:
                    out("\x1b[H\x1b[2JYou escaped the dungeon! Congratulations, a total winner.\r\n")
                    os.read(fd, 1)
                    return
                grid, p, mons, items = new_floor()
            elif ch == ",":
                if tuple(p) in items:
                    items.remove(tuple(p))
                    msg = "You pick up a potion."
            for m in mons:                                   # kobolds chase and bite
                d = max(abs(m[0] - p[0]), abs(m[1] - p[1]))
                if d == 1 and rng.random() < 0.5:
                    hp -= 1
                    msg = "The kobold bites!"
                elif 1 < d < CHASE:
                    m[0] += (p[0] > m[0]) - (p[0] < m[0])
                    m[1] += (p[1] > m[1]) - (p[1] < m[1])
                    if grid[m[1]][m[0]] == "#" or [m[0], m[1]] == p:
                        m[0] -= (p[0] > m[0]) - (p[0] < m[0])
                        m[1] -= (p[1] > m[1]) - (p[1] < m[1])
            if hp <= 0:
                out("\x1b[H\x1b[2JYou die...\r\nKilled by a kobold on dungeon level %d. --More--\r\n" % depth)
                os.read(fd, 1)
                return
            draw(grid, p, mons, items, depth, hp, msg)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
