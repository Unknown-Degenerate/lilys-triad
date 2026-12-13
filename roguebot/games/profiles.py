"""Game profiles: what to launch, which keys do what, how death / victory / prompts look.

Built-in profiles are JSON files in games/profiles/. A JSON file with the same name in <user data>/profiles/ or in
$ROGUEBOT_PROFILES overrides a built-in one field by field, so a modded game is described without touching code.
"""
import glob
import json
import os
import shutil

from roguebot.platform import IS_WINDOWS, user_data_dir
from roguebot.platform import steam

ACTIONS = ["N", "S", "W", "E", "NW", "NE", "SW", "SE", "WAIT", "REST", "DESCEND", "ASCEND", "PICKUP",
           "EXAMINE", "USE", "EQUIP", "THROW", "INVENTORY", "CANCEL", "CONFIRM"]
MOVES = {"N": (0, -1), "S": (0, 1), "W": (-1, 0), "E": (1, 0), "NW": (-1, -1), "NE": (1, -1), "SW": (-1, 1), "SE": (1, 1)}
BUILTIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles")


def _dirs():
    d = [BUILTIN_DIR, os.path.join(user_data_dir(), "profiles")]
    if os.environ.get("ROGUEBOT_PROFILES"):
        d.append(os.environ["ROGUEBOT_PROFILES"])
    return d


def list_profiles():
    names = set()
    for d in _dirs():
        names |= {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(d, "*.json"))}
    return sorted(names)


def load_profile(name_or_path):
    """Merge built-in < user < ROGUEBOT_PROFILES (later wins, dict fields merged one level deep)."""
    if os.path.isfile(name_or_path):
        with open(name_or_path, encoding="utf-8") as f:
            prof = json.load(f)
        prof.setdefault("name", os.path.splitext(os.path.basename(name_or_path))[0])
        return _defaults(prof)
    name = name_or_path.lower().replace(" ", "").replace("-", "").replace("_", "")
    prof, found = {}, False
    for d in _dirs():
        p = os.path.join(d, name + ".json")
        if os.path.isfile(p):
            found = True
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if isinstance(v, dict) and isinstance(prof.get(k), dict):
                    prof[k] = {**prof[k], **v}
                else:
                    prof[k] = v
    if not found:
        raise KeyError(f"unknown game {name_or_path!r}; known: {', '.join(list_profiles())}")
    prof.setdefault("name", name)
    return _defaults(prof)


def _defaults(p):
    p.setdefault("kind", "terminal")
    p.setdefault("keys", {})
    p.setdefault("player_glyphs", ["@", "☺"])
    p.setdefault("glyphs", {})
    p.setdefault("death", [])
    p.setdefault("victory", [])
    p.setdefault("prompts", [])
    p.setdefault("startup", [])
    p.setdefault("size", [80, 24])
    p.setdefault("message_rows", [0])
    p.setdefault("status_rows", [])
    p.setdefault("hud", {})
    p.setdefault("env", {})
    p.setdefault("args", [])
    p.setdefault("executables", {})
    p.setdefault("steam", {"names": [p.get("title", p["name"])], "appids": []})
    return p


def _os_key():
    return "windows" if IS_WINDOWS else "linux"


def identify_game(folder):
    """Which profile matches the executables in this folder? -> profile name or None."""
    if not folder or not os.path.isdir(folder):
        return None
    files = {f.lower() for f in os.listdir(folder)}
    base = os.path.basename(os.path.normpath(folder)).lower().replace(" ", "")
    for name in list_profiles():
        p = load_profile(name)
        if base == name or base in [n.lower().replace(" ", "") for n in p["steam"].get("names", [])]:
            return name
        for cands in p["executables"].values():
            if any("*" not in c and os.path.basename(c).lower() in files for c in cands):
                return name
    return None


def resolve_executable(profile, game_dir=None, refresh_steam=False):
    """-> (command list, working dir). Order: --game-dir, $PATH (terminal games), Steam library."""
    cands = profile["executables"].get(_os_key(), []) or sum(profile["executables"].values(), [])
    folders = []
    if game_dir:
        folders.append(os.path.abspath(game_dir))
    else:
        if profile["kind"] == "terminal":
            for c in cands:
                w = shutil.which(c) if not os.path.isabs(c) else (c if os.path.isfile(c) else None)
                if w:
                    return [w] + list(profile["args"]), os.path.dirname(w)
        sp = steam.find_game(profile["steam"].get("names", []), profile["steam"].get("appids", []), refresh=refresh_steam)
        if sp:
            folders.append(sp)
    for folder in folders:
        for sub in ("", "bin", "Bin", "game", profile.get("title", "")):
            d = os.path.join(folder, sub) if sub else folder
            if not os.path.isdir(d):
                continue
            # Only named candidates. A launcher helper at the root must not hide a binary in bin/.
            matches = (path for c in cands for path in sorted(glob.glob(os.path.join(glob.escape(d), os.path.basename(c))))
                       if os.path.isfile(path))
            exe = next(matches, None)
            if exe:
                cmd = [exe] + list(profile["args"])
                if not IS_WINDOWS and profile.get("wine_on_linux") and exe.lower().endswith(".exe"):
                    if not shutil.which("wine"):
                        raise FileNotFoundError("Cogmind needs Wine. Build with --build-arg WITH_WINE=1")
                    cmd = ["wine"] + cmd
                return cmd, os.path.dirname(exe)
    where = game_dir or "PATH / Steam"
    raise FileNotFoundError(f"{profile['name']}: no executable found in {where} (looked for {cands}); pass --game-dir")
