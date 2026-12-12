"""Operating-system layer: everything that differs between Windows (CMD) and Linux (bash) lives here.

    input      key presses: xdotool (Linux/X11), SendInput (Windows), pty bytes (terminal games)
    capture    screenshots of a window or a display (mss on both systems)
    process    launch / kill a game and all of its children
    steam      find the Steam install and its libraries (cached)
    sound      reaction sounds (victory chime ...) from a user-given folder
"""
import os
import sys

IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
IS_MAC = sys.platform == "darwin"


def user_cache_dir(app="roguebot"):
    """Per-user cache folder: %LOCALAPPDATA%\\roguebot on Windows, $XDG_CACHE_HOME/roguebot (~/.cache) elsewhere.
    ROGUEBOT_CACHE overrides it (Docker mounts a volume there)."""
    if os.environ.get("ROGUEBOT_CACHE"):
        path = os.environ["ROGUEBOT_CACHE"]
    elif IS_WINDOWS:
        path = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local"), app)
    else:
        path = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), app)
    os.makedirs(path, exist_ok=True)
    return path


def user_data_dir(app="roguebot"):
    """Per-user data folder (knowledge, encounter statistics) unless ROGUEBOT_DATA is set."""
    if os.environ.get("ROGUEBOT_DATA"):
        path = os.environ["ROGUEBOT_DATA"]
    elif IS_WINDOWS:
        path = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~\\AppData\\Roaming"), app)
    else:
        path = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), app)
    os.makedirs(path, exist_ok=True)
    return path
