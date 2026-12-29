"""Lily’s Triad (roguebot) command line. Same commands on Linux (bash) and Windows (CMD / PowerShell):

    python -m roguebot play  --game nethack                         endless play cycle (die -> restart, win -> 15 s, restart)
    python -m roguebot play  --game-dir "D:\\Games\\MonsterLily"     a game in a given folder (testing environment)
    python -m roguebot play  --game monsterlily --sounds ./sounds   reaction sounds (victory chime ...) from that folder
    python -m roguebot train --game brogue --tier all --steps 300000 --envs 2 [--forever]
    python -m roguebot coordinator | actor | learner                distributed training (see docker-compose.yml)
    python -m roguebot steam [--refresh]                            where Steam and its games are (cached)
    python -m roguebot games                                        known game profiles and whether they are found
    python -m roguebot doctor                                       what is installed / missing on this machine
"""
import argparse
import json
import os
import sys
import shlex
import time


def _log(msg):
    print(time.strftime("%H:%M:%S ") + str(msg), flush=True)


def _profile(args):
    from roguebot.games.profiles import identify_game, load_profile
    name = args.game or identify_game(args.game_dir)
    if not name:
        sys.exit("Which game? Use --game NAME (see `python -m roguebot games`) or a --game-dir the bot recognises.")
    return load_profile(name)


def _game_dir(args, prof):
    """--game-dir wins; otherwise Steam (auto-detected, cached) for games installed there."""
    if args.game_dir:
        if not os.path.isdir(args.game_dir):
            sys.exit(f"--game-dir {args.game_dir!r} is not a folder")
        return os.path.abspath(args.game_dir)
    if prof.get("kind") in ("graphical", "monsterlily"):
        from roguebot.platform import steam
        p = steam.find_game(prof["steam"].get("names", []), prof["steam"].get("appids", []))
        if p:
            _log(f"[Steam] {prof['name']} found at {p}")
            return p
    return None


def _have_training_stack():
    try:
        import sb3_contrib  # noqa: F401
        import stable_baselines3  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------ play
def cmd_verify(args):
    """Launch one game, require a playable screen and check one wait action."""
    from roguebot.games.env import make_game_env
    from roguebot.platform import user_data_dir
    prof = _profile(args)
    if prof["kind"] == "monsterlily":
        sys.exit("verify supports generic graphical and terminal profiles only")
    folder = os.path.join(user_data_dir(), "verify", os.path.basename(prof["name"]))
    os.makedirs(folder, exist_ok=True)
    cmd = shlex.split(args.cmd, posix=os.name != "nt") if args.cmd else None
    env = make_game_env(prof, _game_dir(args, prof), data_dir=folder, cmd=cmd)
    def capture(label):
        f = env.frame
        if f is not None and f.image is not None:
            import cv2
            if not cv2.imwrite(os.path.join(folder, label + ".png"), f.image):
                raise RuntimeError("Cannot save verification screenshot")
    try:
        env.reset()
        capture("start")
        if not prof["keys"].get("WAIT"):
            sys.exit("No WAIT binding")
        before = env.frame.signature
        if not env.game.act("WAIT"):
            sys.exit("WAIT input failed")
        env.frame = env.game.observe()
        if env.frame.status != "PLAYING" or env.frame.player is None or not env.game.alive():
            sys.exit(f"WAIT failed: {env.frame.status}")
        if prof["name"] == "brogue":
            from roguebot.games.profiles import MOVES
            origin = env.frame.player
            for action in ("N", "E", "W", "S", "NE", "NW", "SE", "SW"):
                if not env.game.act(action):
                    sys.exit("Brogue movement input failed")
                env.frame = env.game.observe()
                capture("move-" + action)
                if env.frame.status != "PLAYING" or not env.frame.player:
                    sys.exit("Lost Brogue player during movement test")
                x, y = env.frame.player
                if (x-origin[0], y-origin[1]) == MOVES[action]:
                    _log(f"[Verify] {action}: {origin} -> {(x,y)}")
                    break
                if (x,y) != origin:
                    sys.exit("Unexpected Brogue displacement")
            else:
                sys.exit("No verified Brogue movement. Training blocked.")
        _log(f"[Verify] {prof['name']} PLAYING player={env.frame.player} "
             f"changed={env.frame.signature != before} output={folder}")
    finally:
        try:
            capture("last")
        finally:
            env.close()


def cmd_play(args):
    from roguebot.core.encounters import EncounterTracker
    from roguebot.core.supervisor import Supervisor
    from roguebot.core.tiers import HierarchicalAgent, PolicySlot, load_slot
    from roguebot.games.env import make_game_env
    from roguebot.platform import user_data_dir
    from roguebot.training.models import RECURRENT, find_tier, resolve_variant
    from roguebot.training.requests import append_requests

    prof = _profile(args)
    game, game_dir = prof["name"], _game_dir(args, prof)
    if args.models:
        os.environ["ROGUEBOT_MODELS"] = os.path.abspath(args.models)
    variant = resolve_variant(game, game_dir, user_data_dir())
    data_dir = os.path.join(user_data_dir(), game, variant)
    os.makedirs(data_dir, exist_ok=True)
    enc = EncounterTracker(path=os.path.join(data_dir, "encounters.json"), variant=variant, log=_log)

    slots = {}
    for tier in ("strategist", "tactician", "executor"):
        path, how = find_tier(game, variant, tier)
        if path and _have_training_stack():
            try:
                slots[tier] = load_slot(path, RECURRENT[tier])
                _log(f"[Play] {tier}: model {path} ({how})")
                continue
            except Exception as exc:
                _log(f"[Play] {tier}: cannot load {path}: {exc}")
        slots[tier] = PolicySlot(None, RECURRENT[tier])
        _log(f"[Play] {tier}: rule-based (no trained model{'' if _have_training_stack() else '; torch/SB3 not installed'})")
    agent = HierarchicalAgent(slots["strategist"], slots["tactician"], slots["executor"], encounters=enc, log=_log)

    sounds = None
    if args.sounds:                                   # no folder given -> the sound routine never runs
        from roguebot.platform.sound import SoundBoard
        sounds = SoundBoard(args.sounds, log=_log)

    def on_retrain(req):
        append_requests(data_dir, game, [req])
        _log(f"[Play] retrain requested ({req['mode']}, {req['monster']}); run `python -m roguebot train --game {game} --forever`")

    cmd = shlex.split(args.cmd, posix=os.name != "nt") if args.cmd else None
    sup = Supervisor(lambda: make_game_env(prof, game_dir, data_dir=data_dir, log=_log, cmd=cmd), agent, sounds=sounds,
                     encounters=enc, victory_pause=args.victory_pause, log=_log,
                     stats_path=os.path.join(data_dir, "play_stats.json"), on_retrain=on_retrain,
                     boss_floor=args.boss_floor, evaluation_path=os.path.join(data_dir, "evaluation.jsonl"),
                     evaluation_context={"game": game, "variant": variant})
    _log(f"[Play] {prof.get('title', game)} variant={variant} dir={game_dir or '(PATH/Steam)'} tiers={agent.describe()} "
         f"episodes={'endless' if args.episodes is None else args.episodes}")
    try:
        stats = sup.run(args.episodes)
    except KeyboardInterrupt:
        sup.stop_flag.set()
        stats = sup.stats
    _log(f"[Play] {json.dumps(stats)}")


# ------------------------------------------------------------------------------------------ train
def cmd_train(args):
    if not _have_training_stack():
        sys.exit("Training needs torch, stable-baselines3 and sb3-contrib: pip install -r requirements.txt "
                 "(or use the Docker setup: docker compose up).")
    from roguebot.platform import user_data_dir
    from roguebot.training.models import resolve_variant
    from roguebot.training.requests import take_requests
    from roguebot.training.trainer import CURRICULUM, train_tier
    prof = _profile(args)
    game, game_dir = prof["name"], _game_dir(args, prof)
    if args.models:
        os.environ["ROGUEBOT_MODELS"] = os.path.abspath(args.models)
    variant = resolve_variant(game, game_dir, user_data_dir())
    data_dir = os.path.join(user_data_dir(), game, variant)
    spec = dict(game=args.game or game, game_dir=game_dir, variant=variant, cmd=shlex.split(args.cmd, posix=os.name != "nt") if args.cmd else None)
    tiers = [t for t, _ in CURRICULUM] if args.tier == "all" else [args.tier]
    share = dict(CURRICULUM)
    for r in range(args.rounds):
        for tier in tiers:
            train_tier(dict(spec, tier=tier), int(args.steps * (share[tier] if args.tier == "all" else 1)),
                       args.envs, mode="scratch" if args.scratch and r == 0 else "new", log=_log)
    while args.forever:                                # retrain requests from play / training (590/600 rule)
        reqs = take_requests(data_dir)
        for req in reqs:
            _log(f"[Train] retrain {req}")
            for tier in [t for t, _ in CURRICULUM]:
                train_tier(dict(spec, tier=tier, focus=req.get("monster")), int(args.steps * share[tier]),
                           args.envs, mode=req.get("mode", "adapt"), log=_log)
        time.sleep(60)


# ------------------------------------------------------------------------------------------ misc
def cmd_steam(args):
    from roguebot.platform import steam
    info = steam.find_steam(refresh=args.refresh)
    if not info:
        print("Steam not found. Set ROGUEBOT_STEAM_DIR or use --game-dir.")
        return
    print(f"Steam: {info['root']}\nLibraries:\n  " + "\n  ".join(info["libraries"]))
    for g in steam.installed_games(info["libraries"]):
        print(f"  [{g['appid']:>8}] {g['name']}  ->  {g['path']}")


def cmd_games(args):
    from roguebot.games.profiles import list_profiles, load_profile, resolve_executable
    for n in list_profiles():
        p = load_profile(n)
        try:
            cmd, _ = resolve_executable(p, None)
            where = " ".join(cmd)
        except FileNotFoundError:
            where = "not found (use --game-dir)"
        print(f"{n:15s} {p['kind']:12s} {p.get('title', '')[:40]:40s} {where}")


def cmd_doctor(args):
    import importlib.util
    import shutil
    from roguebot.platform import IS_WINDOWS
    mods = ["numpy", "cv2", "mss", "gymnasium", "torch", "stable_baselines3", "sb3_contrib", "pyte", "pytesseract"]
    mods += ["winpty"] if IS_WINDOWS else []
    for m in mods:
        print(f"{m:20s} {'ok' if importlib.util.find_spec(m) else 'MISSING'}")
    tools = ["tesseract", "ffplay"] + ([] if IS_WINDOWS else ["xdotool", "wmctrl", "Xvfb", "paplay", "aplay"])
    for t in tools:
        print(f"{t:20s} {shutil.which(t) or 'missing'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roguebot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd_name", required=True)

    def game_args(p):
        p.add_argument("--game", help="profile name (nethack, rogue, brogue, adom, cogmind, cavesofqud, rogueelements, "
                                      "monsterlily) or a profile .json")
        p.add_argument("--game-dir", help="folder with the game (testing environment); default: PATH / Steam")
        p.add_argument("--cmd", help="exact command line to start the game (overrides the profile)")
        p.add_argument("--models", help="model folder (default ./models or $ROGUEBOT_MODELS)")

    from roguebot.training.motion import main as motion_main
    p = sub.add_parser("motion", help="verify directional movement then optionally train 9 actions")
    game_args(p)
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=0)
    duration.add_argument("--hours", type=float, help="Train for this many hours, finishing the last rollout")
    p.add_argument("--variant", default="base", help="Separate save slot for mods or game builds")
    p.add_argument("--resume-from", help="trusted Brogue motion9 diagnostic directory")
    p.set_defaults(func=motion_main)
    p = sub.add_parser("verify", help="test startup and WAIT without training")
    game_args(p)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("play", help="endless play cycle")
    game_args(p)
    p.add_argument("--sounds", help="folder with reaction sounds (victory*.wav ...); none = no sounds")
    p.add_argument("--episodes", type=int, default=None, help="stop after N games (default: never)")
    p.add_argument("--boss-floor", type=int, default=8, help="deepest floor counted as the first boss (default: 8)")
    p.add_argument("--victory-pause", type=float, default=15.0)
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("train", help="train the tiers locally")
    game_args(p)
    p.add_argument("--tier", choices=["all", "executor", "tactician", "strategist"], default="all")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--envs", type=int, default=1, help="games in parallel (Linux/Docker: one Xvfb display each)")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--scratch", action="store_true", help="ignore existing models")
    p.add_argument("--forever", action="store_true", help="afterwards, keep serving retrain requests")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("coordinator")
    p.add_argument("--games", default=os.environ.get("TRAIN_GAMES", "monsterlily"))
    p.add_argument("--steps", type=int, default=int(os.environ.get("TRAIN_STEPS", "1000000")))
    p.add_argument("--rounds", type=int, default=int(os.environ.get("TRAIN_ROUNDS", "2")))
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--state", default=os.environ.get("COORDINATOR_STATE", "/shared/coordinator.json"))
    p.set_defaults(func=lambda a: __import__("roguebot.distributed.coordinator", fromlist=["serve"]).serve(
        port=a.port, state_path=a.state, games=a.games.split(","), steps=a.steps, rounds=a.rounds, log=_log))

    p = sub.add_parser("actor")
    p.add_argument("--slots", type=int)
    p.add_argument("--coordinator")
    p.set_defaults(func=lambda a: __import__("roguebot.distributed.actor", fromlist=["run"]).run(a.slots, None, a.coordinator))

    p = sub.add_parser("learner")
    p.add_argument("--coordinator")
    p.add_argument("--slots", type=int)
    p.set_defaults(func=lambda a: __import__("roguebot.distributed.learner", fromlist=["run"]).run(a.coordinator, a.slots, log=_log))

    p = sub.add_parser("steam")
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(func=cmd_steam)
    sub.add_parser("games").set_defaults(func=cmd_games)
    sub.add_parser("doctor").set_defaults(func=cmd_doctor)

    args = ap.parse_args(argv)
    from roguebot.games.base import GameStartupError
    try:
        args.func(args)
    except GameStartupError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
