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


def _missing_interpreter(executable):
    """Let Popen report a bad shebang instead of masking it with a library preflight error."""
    if not executable:
        return False
    try:
        with open(executable, "rb") as handle:
            header = handle.readline(4096)
    except OSError:
        return False
    if not header.startswith(b"#!"):
        return False
    fields = header[2:].split()
    return bool(fields) and not os.path.exists(fields[0].decode("utf-8", errors="replace"))


def game_env(root, env, executable=None):
    if os.environ.get("ROGUEBOT_DOCKER") == "1":
        try:
            path = str(steam_api(root).parent)
        except FileNotFoundError:
            if _missing_interpreter(executable):
                return env
            raise
        env["LD_LIBRARY_PATH"] = path + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env
