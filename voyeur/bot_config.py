"""Shared runtime registration, with static environment support for standalone use."""
import json
import os
import re
from pathlib import Path

BOTS = ("triad", "yuri")


def read_bots():
    registry = os.environ.get("VOYEUR_REGISTRY")
    if registry:
        try:
            raw = json.loads(Path(registry).read_text())
        except FileNotFoundError:
            raw = {}
    else:
        raw = {}
        for bot in BOTS:
            prefix = bot.upper()
            container = os.environ.get(prefix + "_CONTAINER", "monster-" + bot)
            displays = (os.environ.get(prefix + "_DISPLAYS") or
                        os.environ.get(prefix + "_DISPLAY") or "99")
            if container:
                raw[bot] = dict(container=container, displays=displays.split(","))
    result = {}
    for bot in BOTS:
        if bot not in raw:
            continue
        row = raw[bot]
        container = row["container"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", container):
            raise ValueError("Invalid container for " + bot)
        displays = tuple(dict.fromkeys(str(d) for d in row["displays"]))
        if not displays or any(d not in ("99", "100", "101") for d in displays):
            raise ValueError("Expected displays 99,100,101 for " + bot)
        result[bot] = (container, displays)
    return result


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)
