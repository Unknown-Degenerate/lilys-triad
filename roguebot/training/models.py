"""Where trained tiers live and how they are found.

    <models>/<game>/<variant>/{strategist,tactician,executor}.zip   (+ .json metadata, + _vecnormalize.pkl)
A modded game is its own variant. When a variant has no model for a tier yet, the game's 'base' variant (or any
other variant of that game) is used as the starting point: play uses it as is, training fine-tunes it ("adapt").
"""
import glob
import json
import os
import time

TIERS = ("executor", "tactician", "strategist")
RECURRENT = {"executor": True, "tactician": True, "strategist": False}


def models_root():
    return os.environ.get("ROGUEBOT_MODELS", os.path.join(os.getcwd(), "models"))


def tier_path(game, variant, tier, root=None):
    return os.path.join(root or models_root(), game, variant, f"{tier}.zip")


def find_tier(game, variant, tier, root=None):
    """Best available model file for this tier: own variant, then 'base', then the newest other variant."""
    own = tier_path(game, variant, tier, root)
    if os.path.exists(own):
        return own, "own"
    base = tier_path(game, "base", tier, root)
    if os.path.exists(base):
        return base, "base"
    others = sorted(glob.glob(os.path.join(root or models_root(), game, "*", f"{tier}.zip")), key=os.path.getmtime)
    return (others[-1], "other") if others else (None, None)


def write_meta(path, **kw):
    meta = {"saved": time.time(), **kw}
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def read_meta(path):
    try:
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def resolve_variant(game, game_dir, data_root):
    """Name of the installed variant. The first install fingerprint seen for a game is 'base'; any other
    fingerprint (a mod, a different version) becomes 'mod-<hash>' and starts from base's models."""
    from roguebot.games.base import game_signature
    if not game_dir:
        return "base"
    sig = game_signature(game_dir)
    path = os.path.join(data_root, game, "variants.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, encoding="utf-8") as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    if sig not in known:
        known[sig] = "base" if "base" not in known.values() else f"mod-{sig[:8]}"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(known, f, indent=1)
    return known[sig]
