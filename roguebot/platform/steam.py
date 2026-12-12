"""Find where Steam is installed, its library folders and the games in them. The answer is cached.

Windows: registry (HKCU\\Software\\Valve\\Steam SteamPath, HKLM ...\\WOW6432Node\\Valve\\Steam InstallPath), then the
usual folders. Linux: ~/.steam/steam, ~/.local/share/Steam, Flatpak and Snap locations. ROGUEBOT_STEAM_DIR overrides.

Libraries come from steamapps/libraryfolders.vdf; each installed game has steamapps/appmanifest_<id>.acf with its
"name" and "installdir", so games are found by name or app id without hard-coding paths.

Cache: <user cache>/steam.json. Every cached path is checked to still exist before it is used; a stale cache is
rebuilt automatically, and `--refresh` (find_steam(refresh=True)) forces it.
"""
import glob
import json
import os
import re
import time

from . import IS_WINDOWS, user_cache_dir

CACHE_NAME = "steam.json"


# ---------------------------------------------------------------- VDF (Valve KeyValues text format)
_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}])')


def parse_vdf(text):
    """Minimal KeyValues parser: nested dicts of strings. Enough for libraryfolders.vdf and appmanifest .acf."""
    stack, cur, key = [], {}, None
    root = cur
    for m in _TOKEN.finditer(text):
        s, brace = m.group(1), m.group(2)
        if brace == "{":
            new = {}
            if key is not None:
                cur[key] = new
            stack.append(cur)
            cur, key = new, None
        elif brace == "}":
            cur = stack.pop() if stack else root
            key = None
        elif key is None:
            key = s.replace("\\\\", "\\")
        else:
            cur[key] = s.replace("\\\\", "\\")
            key = None
    return root


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


# ---------------------------------------------------------------- locating Steam
def _registry_candidates():
    out = []
    if not IS_WINDOWS:
        return out
    try:
        import winreg
    except ImportError:
        return out
    for hive, sub, val in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                           (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
                           (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath")):
        try:
            with winreg.OpenKey(hive, sub) as k:
                out.append(os.path.normpath(winreg.QueryValueEx(k, val)[0]))
        except OSError:
            pass
    return out


def steam_candidates():
    c = []
    if os.environ.get("ROGUEBOT_STEAM_DIR"):
        c.append(os.environ["ROGUEBOT_STEAM_DIR"])
    if IS_WINDOWS:
        c += _registry_candidates()
        for var in ("ProgramFiles(x86)", "ProgramFiles"):
            if os.environ.get(var):
                c.append(os.path.join(os.environ[var], "Steam"))
        c += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam", r"D:\Steam", r"D:\SteamLibrary"]
    else:
        h = os.path.expanduser("~")
        c += [os.path.join(h, ".steam", "steam"), os.path.join(h, ".steam", "root"),
              os.path.join(h, ".local", "share", "Steam"),
              os.path.join(h, ".var", "app", "com.valvesoftware.Steam", ".local", "share", "Steam"),
              os.path.join(h, "snap", "steam", "common", ".local", "share", "Steam"),
              "/usr/local/games/steam", "/opt/steam"]
    seen, out = set(), []
    for p in c:
        try:
            rp = os.path.realpath(p)
        except OSError:
            continue
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def _is_steam_root(path):
    return os.path.isdir(os.path.join(path, "steamapps"))


def libraries(root):
    """Every library folder (the root first). Old and new libraryfolders.vdf layouts are both handled."""
    libs = [root]
    for vdf in (os.path.join(root, "steamapps", "libraryfolders.vdf"), os.path.join(root, "config", "libraryfolders.vdf")):
        text = _read(vdf)
        if not text:
            continue
        data = parse_vdf(text)
        block = data.get("libraryfolders") or data.get("LibraryFolders") or {}
        for k, v in block.items():
            if not k.isdigit():
                continue
            path = v.get("path") if isinstance(v, dict) else v          # new layout: {"path": ...}; old: "1" "D:\\..."
            if path and os.path.isdir(os.path.join(path, "steamapps")):
                libs.append(os.path.normpath(path))
    out, seen = [], set()
    for p in libs:
        key = os.path.normcase(os.path.realpath(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def installed_games(libs):
    """-> list of {appid, name, path} from every appmanifest in every library."""
    games = []
    for lib in libs:
        for acf in glob.glob(os.path.join(lib, "steamapps", "appmanifest_*.acf")):
            st = parse_vdf(_read(acf) or "").get("AppState", {})
            if not st.get("installdir"):
                continue
            path = os.path.join(lib, "steamapps", "common", st["installdir"])
            if os.path.isdir(path):
                games.append({"appid": st.get("appid", ""), "name": st.get("name", st["installdir"]), "path": path})
    return games


# ---------------------------------------------------------------- cache
def _cache_path():
    return os.path.join(user_cache_dir(), CACHE_NAME)


def _load_cache():
    try:
        with open(_cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        if data.get("root") and _is_steam_root(data["root"]):
            data["libraries"] = [l for l in data.get("libraries", []) if os.path.isdir(l)]
            data["games"] = {k: v for k, v in data.get("games", {}).items() if os.path.isdir(v)}
            return data
    except (OSError, ValueError):
        pass
    return None


def _save_cache(data):
    tmp = _cache_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, _cache_path())


def find_steam(refresh=False):
    """-> {"root", "libraries", "games": {key: path}, "checked"} or None when Steam is not installed."""
    if not refresh:
        cached = _load_cache()
        if cached:
            return cached
    root = next((p for p in steam_candidates() if _is_steam_root(p)), None)
    if root is None:
        return None
    data = {"root": root, "libraries": libraries(root), "games": {}, "checked": time.time()}
    _save_cache(data)
    return data


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def find_game(names=(), app_ids=(), refresh=False):
    """Install folder of a Steam game matched by app id or by (normalised) name / install dir; cached per query."""
    info = find_steam(refresh=refresh)
    if not info:
        return None
    key = "|".join(sorted(map(str, app_ids))) + "#" + "|".join(sorted(_norm(n) for n in names))
    if key in info["games"]:
        return info["games"][key]
    wanted = {_norm(n) for n in names}
    hit = None
    for g in installed_games(info["libraries"]):
        if str(g["appid"]) in {str(a) for a in app_ids} or _norm(g["name"]) in wanted \
                or _norm(os.path.basename(g["path"])) in wanted:
            hit = g["path"]
            break
    if hit:
        info["games"][key] = hit
        _save_cache(info)
    return hit
