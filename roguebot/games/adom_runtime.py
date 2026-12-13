"""Resolve the game's own Steamworks redistributable, never a host-wide library path."""
import os
from pathlib import Path


def steam_api(root):
    for lib in sorted(Path(root).rglob("libsteam_api.so")):
        if lib.is_file():
            with lib.open("rb") as f:
                header = f.read(20)
            if header.startswith(b"\x7fELF\x01\x01") and header[18:20] == b"\x03\x00":
                return lib
    raise FileNotFoundError(f"No 32-bit x86 libsteam_api.so under {root}. "
                            "Verify ADOM files in Steam, or set ADOM_STEAM_API to the game's 32-bit library.")


def game_env(root, env):
    if os.environ.get("ROGUEBOT_DOCKER") == "1":
        path = str(steam_api(root).parent)
        env["LD_LIBRARY_PATH"] = path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env
