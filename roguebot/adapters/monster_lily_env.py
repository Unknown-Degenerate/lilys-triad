import subprocess
import time
import os
import re
import shutil
import sys
from .examine_reader import clean_lines
from roguebot.core import features as F
from roguebot.core.monsters import MonsterBook
from roguebot.platform import IS_WINDOWS
from roguebot.platform import process as proc_util
from roguebot.platform.input import GameController
from .screen_parser import MonsterLilyScreenParser
from .settings_ocr import SettingsFixer, patch_options, read_settings as read_settings_ocr
from .knowledge_learner import KnowledgeLearner
from .inventory_reader import InventoryReader
from .log_images import images_enabled, save_image, log_dir
from .enchant_tracker import EnchantTracker


ENV_VERSION = "2026-12-12.1 (vi keys hjkl/yubn, REST on numpad 5, EXAMINE, OCR settings enforcement, Windows support)"


def _envf(name, default):
    return float(os.environ.get(name, default))


# Cells of the 27x12 map window that never count as walkable / are not "a tile you can stand on".
WALL_GLYPHS = {"#", " ", "?"}
ITEM_GLYPHS = {"%", "!", "?", "*", "$", "=", "|", "/", "\\", "(", ")", "["}
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0),
         "UP_LEFT": (-1, -1), "UP_RIGHT": (1, -1), "DOWN_LEFT": (-1, 1), "DOWN_RIGHT": (1, 1)}
DIAGONALS = ("UP_LEFT", "UP_RIGHT", "DOWN_LEFT", "DOWN_RIGHT")


class MonsterLilyEnv:
    def __init__(self, discovery_manager, game_path=None):
        # Read GAME_PATH from environment, fallback to default
        self.game_path = game_path or os.environ.get("GAME_PATH", "/app/game/MonsterLily/monsterlily")
        self.controller = GameController(window_name="MonsterLily")
        self.parser = MonsterLilyScreenParser(discovery_manager)
        self.proc = None
        self.steps = 0
        self.max_steps = 15000
        # Floor 1: a game whose '>' has not been seen after this many steps is thrown away (0 = off).
        self.stairs_deadline = int(os.environ.get("STAIRS_DEADLINE", "4000"))
        # A step with the inventory open must cost more than a step of play, or hiding there pays off.
        self.r_inv_step = _envf("R_INV_STEP", "-0.1")
        self.r_inv_forced = _envf("R_INV_FORCED", "-1")

        self.prev_hp = 30
        self.prev_max_hp = 30
        self.prev_level = 1
        self.current_floor = 1
        self.prev_map = None
        self.is_detected = False
        self.has_rash = False
        self.has_purity = False
        self.active_statuses = []
        self.altar_requirement = None

        # ---- reward shaping knobs (all overridable with environment variables) ----
        self.r_depth = _envf("R_DEPTH", "25")                 # first arrival on a deeper floor
        self.r_explore = _envf("R_EXPLORE", "0.02")           # per newly known map cell (per-floor high-water mark)
        self.r_stairs_seen = _envf("R_STAIRS_SEEN", "1.0")    # first time '>' is in view on a floor
        self.r_hp_loss = _envf("R_HP_LOSS", "10")             # x (hp lost / max hp)
        self.r_fountain = _envf("R_FOUNTAIN", "5")
        self.fountain_cap = int(_envf("FOUNTAIN_CAP", "3"))   # fountain rewards per episode
        self.max_floor_jump = 2                               # a bigger jump in the parsed floor is an OCR error

        self.r_pray = _envf("R_PRAY", "1")                   # kneeling at an altar (max 3 per floor)
        self.r_altar_death = _envf("R_ALTAR_DEATH", "30")    # "The goddess accepts the death of ..."
        self.r_altar_visit = _envf("R_ALTAR_VISIT", "1")     # first time standing on an altar on a floor
        self.altar_noise = os.environ.get("ALTAR_NOISE", "yes").lower()      # answer to "Pray to the god of noise?"
        self.r_unlock = _envf("R_UNLOCK", "5")              # a crystal used on a locked descent
        self.r_crystal = _envf("R_CRYSTAL", "3")            # first crystal picked up while the descent is locked
        self.stairs_locked = False          # locked descents print nothing: detected by pressing descend and seeing no change
        self.descend_noops = 0              # consecutive descend presses on the stairs that changed nothing on screen
        self.crystal_rewarded = False
        self._pending_bonus = 0.0
        self.crystals = 0                   # crystals in the bag (from the inventory scan)
        self.monsters = MonsterBook()
        self._last_modal = ""
        self.area, self._area_offset, self._hud_crystal = "Hall", {"Hall": 0}, False
        self.prayers, self.altar_done, self.altar_visited = 0, False, False

        self.best_floor = 1
        self._floor_pending = None
        self.floor_known_best = 0
        self.floor_steps = 0
        self.stairs_seen_floor = self.stairs_listed = False
        self.under_tile = " "                                 # glyph of the tile the player stands on
        self.fountain_uses = 0
        self.truncated = False
        self.perf = {"key": 0.0, "settle": 0.0, "perceive": 0.0, "macro": 0.0, "n": 0}

        # In-game settings must match the target before training starts so
        # every episode runs in the same environment (see settings_reader.py).
        self.settings_verified = False
        self.learner = KnowledgeLearner(worker_id=os.environ.get("DISPLAY", ":99"))
        self._prompt_seen = set()
        self.enchants = EnchantTracker()            # reward for a new best total of +x enchantment owned
        self._pending_enchant_reward = 0.0
        self._enchant_dirty = False
        self._enchant_scan_step = -999
        self.enchant_scan_gap = int(os.environ.get("ENCHANT_SCAN_MIN_STEPS", "5"))
        self._last_screen_type = "GAMEPLAY"
        self._last_action = None
        self._inv_streak = 0
        self.episode_seed = None
        print(f"[Env] monster_lily_env {ENV_VERSION}", flush=True)
        self._settings_changed = False
        self._settings_passes = 0
        self.settings_fixer = SettingsFixer(log=lambda m: print(m, flush=True))

        self.action_map = {
            0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT",
            4: "WAIT", 5: "DESCEND", 6: "PICKUP",
            # (DRINK used to be action 7, but it sent the same key as WAIT: removed as a duplicate)
            7: "PEE", 8: "OPEN_INV", 9: "CANCEL",
            # Inventory actions work from what the screen shows (item letters are assigned by the
            # game and differ per item), not from fixed keys:
            10: "USE_ITEM",          # next scroll/potion/other consumable, round-robin
            11: "EQUIP_BEST",        # equip the best weapon/armour whose level requirement is met
            12: "DROP_WORST_ARMOR",  # drop the weakest spare armour ('d'); on an altar this is the offering
            # appended so the numbers above keep their meaning
            13: "UP_LEFT", 14: "UP_RIGHT", 15: "DOWN_LEFT", 16: "DOWN_RIGHT",   # y u b n
            17: "THROW",             # t -> pick an item -> the game targets an enemy -> Enter
            18: "REST",              # numpad 5 (the settings map Numpad 5 to Rest)
            19: "EXAMINE",           # x: examine the nearest unknown thing, learn its card, close it
        }
        keys = os.environ.get("DIAGONAL_KEYS", "y,u,b,n").split(",")
        self.diagonal_keys = dict(zip(DIAGONALS, (k.strip() for k in keys)))
        self.portal_choice = os.environ.get("PORTAL_CHOICE", "2")    # "The portal splits": 1 Ward, 2 Labs
        self.inv_capacity = int(os.environ.get("INV_CAPACITY", "26"))
        self.inv_count = 0
        self._item_cache = {}                       # item name -> parsed detail
        self._use_index = 0
        self._use_attempt = None                    # last item + inventory signature, to stop no-op retries
        self.equipped_score = {"weapon": 0.0, "armor": 10.0}     # Fist / Ragged Skirt at the start
        self.inv_max_steps = int(os.environ.get("INV_MAX_STEPS", "6"))
        self.altar_offer = os.environ.get("ALTAR_OFFER", "yes").lower()   # answer to "Offer your X to the God of Pantsu?"
        self._last_msgs = []
        self.num_actions = len(self.action_map)

    @property
    def FEEDBACK_DIR(self):
        return os.path.join(log_dir(), "feedback")

    def _save_feedback(self, frame, display_id):
        """Save an UNKNOWN frame as logs/feedback/unknown_<display>_<NNNNN>.png.

        The counter continues from whatever is already in the folder, so
        restarts and the 3 parallel workers never overwrite each other.
        """
        if not images_enabled():
            return None
        os.makedirs(self.FEEDBACK_DIR, exist_ok=True)
        while True:
            n = getattr(self, "_feedback_n", None)
            if n is None:
                n = 0
                for name in os.listdir(self.FEEDBACK_DIR):
                    if name.startswith(f"unknown_{display_id}_") and name.endswith(".png"):
                        try:
                            n = max(n, int(name.rsplit("_", 1)[1][:-4]) + 1)
                        except ValueError:
                            pass
            path = os.path.join(self.FEEDBACK_DIR, f"unknown_{display_id}_{n:05d}.png")
            self._feedback_n = n + 1
            if not os.path.exists(path):
                save_image(path, frame)
                print(f"[Env {display_id}] Saved UNKNOWN frame to {path}")
                return path

    def _stop_game(self):
        """Stop the game without ever blocking.

        SDL turns SIGTERM into a quit event, and Monster Lily answers that with its
        "Overwrite last save?" dialog instead of exiting, so a bare terminate()+wait()
        hangs forever (and with SubprocVecEnv one hung worker stalls all of them).
        """
        proc_util.stop(self.proc, grace=3.0)       # whole process tree, bounded (Windows: taskkill /T)

    # Where the game keeps its per-user data (platformdirs: <XDG_DATA_HOME>/<app name>).
    DATA_DIR_NAME = "Monster Lily"
    OPTIONS_FILE = "options-fullgame.json"

    def _prepare_home(self, env, display_id):
        """Give this worker its own HOME so options, saves and high scores are not shared.

        Three games under one HOME fought over one save slot and one options file. The
        options file is seeded from OPTIONS_TEMPLATE (default: options-fullgame.template.json
        next to the project) only when the worker's own copy does not exist yet; the game
        rewrites it afterwards as usual. ISOLATE_HOME=0 restores the shared HOME.
        """
        in_docker = os.path.exists("/.dockerenv") or os.environ.get("ROGUEBOT_DOCKER") == "1"
        if os.environ.get("ISOLATE_HOME", "1" if in_docker else "0") == "0":
            # the user's own install (desktop / Windows / Steam): use the real options file, only patch it
            return self._user_data_dir()
        home = os.path.join(os.environ.get("ML_HOME_BASE", "/tmp/mlhome"), display_id)
        env["HOME"] = home
        env["XDG_DATA_HOME"] = os.path.join(home, ".local", "share")
        env["XDG_CONFIG_HOME"] = os.path.join(home, ".config")
        env["XDG_CACHE_HOME"] = os.path.join(home, ".cache")
        data_dir = os.path.join(env["XDG_DATA_HOME"], self.DATA_DIR_NAME)
        os.makedirs(data_dir, exist_ok=True)
        target = os.path.join(data_dir, self.OPTIONS_FILE)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        template = os.environ.get("OPTIONS_TEMPLATE", os.path.join(root, "options-fullgame.template.json"))
        if not os.path.exists(target) and os.path.exists(template):
            shutil.copyfile(template, target)
            print(f"[Env] Seeded {target} from {template}", flush=True)
        return data_dir

    def _user_data_dir(self):
        """The game's real per-user data folder (options-fullgame.json lives there)."""
        if IS_WINDOWS:
            bases = [os.environ.get("APPDATA", ""), os.environ.get("LOCALAPPDATA", ""),
                     os.path.join(os.path.expanduser("~"), "Documents", "My Games")]
        else:
            bases = [os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")]
        cands = [os.path.join(b, n) for b in bases if b for n in (self.DATA_DIR_NAME, "MonsterLily", "Kasha Club/Monster Lily")]
        return next((c for c in cands if os.path.exists(os.path.join(c, self.OPTIONS_FILE))), cands[0])

    def _read_seed(self, data_dir):
        """Seed of the world just generated (the game logs 'Generated game with SEED n')."""
        try:
            with open(os.path.join(data_dir, "log", "game.log"), encoding="utf-8", errors="replace") as f:
                found = re.findall(r"Generated game with SEED (\d+)", f.read()[-8192:])
            return int(found[-1]) if found else None
        except OSError:
            return None

    def launch(self):
        self._stop_game()

        if not os.path.exists(self.game_path):
            raise FileNotFoundError(f"Monster Lily not found at {self.game_path} (use --game-dir or GAME_PATH)")

        game_dir = os.path.abspath(os.path.dirname(self.game_path))
        game_binary = os.path.basename(self.game_path)

        env = os.environ.copy()
        if not IS_WINDOWS:
            env["SDL_VIDEODRIVER"] = "x11"
            env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1" if os.environ.get("ROGUEBOT_DOCKER") == "1" else "0")
            env["LD_LIBRARY_PATH"] = f"{game_dir}:" + env.get("LD_LIBRARY_PATH", "")
        display_id_for_home = env.get("DISPLAY", ":99").replace(":", "") or "0"
        self.data_dir = self._prepare_home(env, display_id_for_home)
        # options that are certain (auto pickup off, icon graphics off, full screen) are written before launch;
        # SFX / music volume are kept as they are. The rest is enforced on the SETTINGS screen.
        patch_options(os.path.join(self.data_dir, self.OPTIONS_FILE), log=lambda m: print(m, flush=True))

        print(f"[Env] Launching {game_binary} on {env.get('DISPLAY', 'desktop')} at {game_dir}")
        os.makedirs(log_dir(), exist_ok=True)
        display_id = env.get("DISPLAY", ":99").replace(":", "") or "0"
        cmd = [self.game_path] if IS_WINDOWS else [f"./{game_binary}"]
        self.proc = proc_util.launch(cmd, cwd=game_dir, env=env, log_path=f"{log_dir()}/game_{display_id}.log")
        # Bind keyboard input to this exact game process, not whichever window happens to have focus.
        self.controller.display = env.get("DISPLAY", ":0")
        self.controller.set_target_pid(self.proc.pid)

        time.sleep(3)
        if not IS_WINDOWS:                              # force full screen on X11 (the options file asks for it too)
            for args in (["wmctrl", "-r", "MonsterLily", "-e", "0,0,0,1920,1080"],
                         ["wmctrl", "-r", "MonsterLily", "-b", "add,fullscreen"]):
                try:
                    subprocess.run(args, env=env, timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass

    def _log_options_file(self):
        """Print the game's options file (path and content) once settings are verified."""
        path = os.path.join(getattr(self, "data_dir", ""), self.OPTIONS_FILE)
        try:
            with open(path, encoding="utf-8") as f:
                print(f"[Env] Game options file: {path}: {f.read().strip()[:500]}", flush=True)
            return path
        except OSError:
            print(f"[Env] options file not found at {path}", flush=True)
            return None

    def _settings_next_key(self, frame):
        """Next key to bring the SETTINGS screen to the target (settings_ocr.TARGET).

        Returns a key name, "WAIT" (nothing to press yet) or None (all rows match). Closed loop: every call
        re-reads the screen. SFX / Music volume are never pressed."""
        reading = read_settings_ocr(frame)
        key = self.settings_fixer.next_key(reading)
        if key in ("Left", "Right"):
            self._settings_changed = True
            print(f"[Env] Settings: {reading.get('cursor')!r} reads {reading['rows'].get(reading.get('cursor'))!r}; pressing {key}.")
        return key

    def reset(self):
        print(f"[Env {os.environ.get('DISPLAY', ':99')}] reset: launching the game "
              f"(first reset also verifies the settings, up to {240 if not self.settings_verified else 90}s)", flush=True)
        self.launch()
        time.sleep(6)

        display_id = os.environ.get("DISPLAY", ":99").replace(":", "")

        # Reset the capture cache so a previous episode's frame cannot be reused.
        self.parser.last_frame_hash = None
        self.parser.last_state = None
        self._use_attempt = None
        # The first reset also verifies/sets the in-game settings (and may restart the game).
        max_wait = 90 if self.settings_verified else 240
        start_time = time.time()
        state = None
        frame = None
        last_screen = None
        stable_gameplay_frames = 0
        last_startup_key = 0.0
        last_debug_dump = 0.0
        unknown_since = None

        attempts = {}  # presses tried on the current screen, cleared when it changes
        disp = os.environ.get("DISPLAY")

        def press(key):
            nonlocal last_startup_key
            if self.controller.send_key(key, delay=0.1):
                last_startup_key = time.time()

        while time.time() - start_time < max_wait:
            state, frame = self.parser.process_frame()
            screen_type = state.get("screen_type", "UNKNOWN")
            now = time.time()
            if screen_type != last_screen:
                print(f"[Env {disp}] Reset screen: {screen_type}"
                      + (f" (menu_index={state.get('menu_index')})" if screen_type == "MAIN_MENU" else ""))
                last_screen = screen_type
                attempts.clear()

            # Periodically save what the bot sees so a stuck startup can be diagnosed.
            if now - last_debug_dump >= 10.0:
                last_debug_dump = now
                try:
                    if screen_type == "UNKNOWN":
                        self._save_feedback(frame, display_id)
                    else:
                        save_image(f"{log_dir()}/stuck_{display_id}_{screen_type}.png", frame)
                except Exception:
                    pass

            # Do not accept a single transient GAMEPLAY classification.
            if screen_type == "GAMEPLAY":
                unknown_since = None
                stable_gameplay_frames += 1
                if stable_gameplay_frames >= 5:
                    print(f"[Env] Gameplay ready on {disp}.")
                    self._last_screen_type = "GAMEPLAY"
                    self.episode_seed = self._read_seed(getattr(self, "data_dir", ""))
                    if self.episode_seed is not None:
                        print(f"[Env {disp}] World seed {self.episode_seed}", flush=True)
                    break
                time.sleep(0.3)
                continue
            stable_gameplay_frames = 0

            can_act = now - last_startup_key >= 0.8
            n = attempts.get(screen_type, 0)

            if screen_type != "UNKNOWN":
                unknown_since = None

            if screen_type == "MAIN_MENU":
                # Menu: [Continue, New Game, Settings, Scores, Credit, Exit].
                # The cursor start position depends on whether a save exists,
                # so read it from the screen. Until the in-game settings have
                # been verified we go to "Settings" (2), afterwards "New Game" (1).
                target = 1 if self.settings_verified else 2
                idx = state.get("menu_index")
                if can_act and idx is not None:
                    if idx == target:
                        print(f"[Env {disp}] Main menu: opening "
                              f"{'New Game' if target == 1 else 'Settings'}.")
                        press("Return")
                    elif idx < target:
                        press("Down")
                    else:
                        press("Up")
                    attempts[screen_type] = n + 1
            elif screen_type == "OVERWRITE_SAVE":
                # Orange Y / N are hotkeys. Try 'y' twice, then Enter as a fallback.
                if can_act:
                    press("Return" if n % 3 == 2 else "y")
                    attempts[screen_type] = n + 1
            elif screen_type == "SETTINGS":
                if can_act:
                    key = None if self.settings_verified else self._settings_next_key(frame)
                    if key == "WAIT":
                        pass
                    elif key is not None:
                        press(key)
                    else:
                        # Everything matches the target (or we are only passing through).
                        press("Escape")
                        attempts[screen_type] = n + 1
                        if not self.settings_verified:
                            if self._settings_changed:
                                self._settings_passes += 1
                                self._settings_changed = False
                                self.settings_fixer = SettingsFixer(log=lambda m: print(m, flush=True))
                                if self._settings_passes >= 3:
                                    print(f"[Env {disp}] WARNING: settings still not at target after "
                                          f"{self._settings_passes} passes; continuing anyway.")
                                    self.settings_verified = True
                                else:
                                    # Some settings need a restart: relaunch, then verify again.
                                    print(f"[Env {disp}] Settings changed; restarting game to apply.")
                                    time.sleep(1.5)
                                    self.launch()
                                    time.sleep(6)
                                    self.parser.last_frame_hash = None
                                    self.parser.last_state = None
                                    attempts.clear()
                                    last_screen = None
                                    continue
                            else:
                                print(f"[Env {disp}] Settings verified at target.")
                                self.settings_verified = True
                                self._log_options_file()
            elif screen_type in ("PRESS_ANY_KEY", "INTRO", "FIRST_LAUNCH"):
                if can_act:
                    print(f"[Env {disp}] Confirming {screen_type} with Enter.")
                    press("Return")
                    attempts[screen_type] = n + 1
            elif screen_type == "YES_NO_PROMPT":
                # e.g. "Collect items automatically?" -> always No (matches Auto Pickup: Off)
                if can_act:
                    print(f"[Env {disp}] Yes/No prompt '{state.get('prompt_text', '')}' -> No.")
                    press("n")
                    attempts[screen_type] = n + 1
            elif screen_type in ("MODAL", "INVENTORY"):
                if can_act:
                    press("Escape")
                    attempts[screen_type] = n + 1
            elif screen_type in ("BLANK", "LOADING"):
                pass  # loading; just wait
            elif screen_type == "LABELED":
                # A screen you taught with tools/label_screen.py.
                action = state.get("label_action", "wait")
                if action.startswith("key:") and can_act and n < 5:
                    print(f"[Env {disp}] Taught screen '{state.get('label_name')}' -> {action}")
                    press(action[4:])
                    attempts[screen_type] = n + 1
            else:
                # UNKNOWN: wait, then nudge with Escape (harmless in every menu,
                # and counts as "any key" on splash screens). Never Enter.
                if unknown_since is None:
                    unknown_since = now
                if now - unknown_since >= 10.0 and now - last_startup_key >= 5.0:
                    print(f"[Env {disp}] Stuck on UNKNOWN; nudging with Escape.")
                    press("Escape")
            time.sleep(0.35)
        else:
            display = os.environ.get("DISPLAY", "unknown")
            last = None if state is None else state.get("screen_type")
            raise RuntimeError(
                f"Game on {display} did not reach GAMEPLAY within {max_wait}s; "
                f"last detected screen: {last}. Check game log and {log_dir()}/stuck_*.png."
            )

        # Reset trackers
        state, frame = self.parser.process_frame()
        save_image(f"{log_dir()}/debug_frame_{display_id}.png", frame)

        self.steps = 0
        self.prev_hp = state.get("ui", {}).get("hp", 30)
        self.prev_max_hp = state.get("ui", {}).get("max_hp", 30)
        self.prev_level = state.get("ui", {}).get("level", 1)
        self.prev_map = state.get("map", None)
        self.current_floor = 1
        self.is_detected = False
        self.has_rash = False
        self.has_purity = False
        self.active_statuses = []
        self.altar_requirement = None
        self.enchants.reset()
        self._pending_enchant_reward = 0.0
        self._enchant_dirty = False
        self._enchant_scan_step = -999
        self._reset_progress_trackers()
        self._voyeur_terminal_logged = False
        self._voyeur_event("start")
        self._last_msgs = []
        self._inv_streak = 0
        self.inv_count = 0
        self.equipped_score = {"weapon": 0.0, "armor": 10.0}
        self._item_cache.clear()

        return state

    def _reset_progress_trackers(self):
        self.best_floor = 1
        self._floor_pending = None
        self._new_floor_trackers()
        self.under_tile = " "
        self.fountain_uses = 0
        self.truncated = False
        self._last_modal = ""
        self.area, self._area_offset, self._hud_crystal = "Hall", {"Hall": 0}, False
        self.crystals = 0
        self.bladder_ready = False

    def _new_floor_trackers(self):
        self.altar_requirement = None        # altars are per floor
        self.stairs_locked, self.descend_noops, self.crystal_rewarded = False, 0, False
        self.floor_unlocked = False
        self.offer_tries = 0
        self.prayers, self.altar_done, self.altar_visited = 0, False, False
        self.floor_known_best = -1          # -1: take the first frame of the floor as the baseline
        self.floor_steps = 0
        self.stairs_seen_floor = False

    def _find_player(self, grid):
        if not grid:
            return -1, -1
        for y in range(len(grid)):
            for x in range(len(grid[0])):
                if grid[y][x].startswith("@"):
                    return x, y
        return -1, -1

    # Screens that mean the run is over (the death screen can be skipped by a stray key,
    # leaving the bot "playing" in the main menu), and screens that are just waiting.
    TERMINAL_SCREENS = ("MAIN_MENU", "PRESS_ANY_KEY", "FIRST_LAUNCH", "INTRO", "SETTINGS")
    WAIT_SCREENS = ("LOADING", "BLANK")

    def _wait_out_loading(self, state, frame, timeout=40.0):
        """New floors show 'Generating world...'; wait for it instead of acting on it."""
        t0 = time.time()
        while (time.time() - t0 < timeout and (
                state.get("screen_type") in self.WAIT_SCREENS or
                (state.get("screen_type") == "LABELED" and state.get("label_action") == "wait"))):
            time.sleep(0.5)
            state, frame = self.parser.process_frame()
        return state, frame

    PROMPT_KEYS = ["n", "n", "N", "Escape"]
    PROMPT_KEYS_YES = ["y", "y", "Y", "Escape"]      # Escape = "No" if Yes never registers

    # Messages that matter for reward (regexes on the message line).
    EVENT_RULES = [
        (re.compile(r"pleased (by|with) your offering", re.I), 5.0, "altar_offering"),
        (re.compile(r"learned how to play feisty", re.I), 10.0, "learned_feisty"),
        (re.compile(r"purity obtained", re.I), 3.0, "purity_obtained"),
        (re.compile(r"floor rumbles", re.I), 2.0, "altar_noise_done"),          # noise altar accepted
        (re.compile(r"god rejects", re.I), -1.0, "altar_rejected"),             # "These underpants have not been used."
        (re.compile(r"lack (the )?confidence", re.I), -0.3, "level_too_low"),
        (re.compile(r"inventory full", re.I), -0.1, "inventory_full"),
    ]

    def _event_reward(self, state):
        """Reward/penalty for new messages (each distinct message line counts once)."""
        lines = state.get("message_log") or []
        total = 0.0
        for line in lines:
            if line in self._last_msgs:
                continue
            for rx, value, name in self.EVENT_RULES:
                if rx.search(line):
                    total += value
                    print(f"[Env {os.environ.get('DISPLAY', ':99')}] event {name}: {line!r} ({value:+.1f})", flush=True)
        self._last_msgs = list(lines)
        return total

    def _close_menus(self, state, frame, tries=3):
        """Escape out of an open inventory / item menu, but only while one is open
        (Escape in plain gameplay opens the Save-and-Quit dialog)."""
        for _ in range(tries):
            if state.get("screen_type") not in ("INVENTORY", "MODAL"):
                break
            self.controller.send_key("Escape", delay=0.1)
            time.sleep(0.15)
            state, frame = self.parser.process_frame()
            state, frame = self._clear_prompts(state, frame)
        return state, frame

    # ---- inventory macros (driven by what the inventory screen actually shows) ----------
    def _inv_reader(self):
        if not hasattr(self, "_inv"):
            self._inv = InventoryReader(self.parser.glyphs)
        return self._inv

    def _wait_frame(self, pred, tries=10, pause=0.15):
        """Re-read frames until pred(state, frame) is true; returns (state, frame, ok)."""
        state = frame = None
        for _ in range(tries):
            time.sleep(pause)
            state, frame = self.parser.process_frame()
            if pred(state, frame):
                return state, frame, True
        return state, frame, False

    def _note_tab(self, tab, items):
        """Feed a tab the bot has just read to the enchantment tracker."""
        if tab == "Items" and not getattr(self, "_hud_crystal", False):
            before = self.crystals
            self.crystals = sum(it.get("qty", 1) or 1 for it in items if "crystal" in it["name"].lower())
            if self.stairs_locked and self.crystals < before:           # used on the stairs: they open
                self.stairs_locked, self.descend_noops = False, 0
                self._pending_bonus += self.r_unlock
                print(f"[Env {os.environ.get('DISPLAY', ':99')}] crystal used, descent unlocked (+{self.r_unlock:.0f})", flush=True)
            elif self.stairs_locked and self.crystals > before and not self.crystal_rewarded:
                self.crystal_rewarded = True                            # one per floor: dropping and re-picking pays nothing
                self._pending_bonus += self.r_crystal
        gain = self.enchants.observe(tab, items)
        if gain > 0:
            self._pending_enchant_reward += gain
            print(f"[Env {os.environ.get('DISPLAY', ':99')}] enchant record: total value "
                  f"{self.enchants.best:.2f} (reward {gain:+.1f})", flush=True)

    def _open_inventory(self):
        """Open the inventory on its Items tab -> parsed list dict, or None.

        Also reads the Equip tab when it is not known yet (worn gear is not listed on the
        Items tab) so the enchantment record always sees everything the player owns.
        """
        reader = self._inv_reader()
        if self._last_screen_type != "INVENTORY":
            self.controller.send_key("i", delay=0.1)
        peeked = False
        for attempt in range(8):
            state, frame, ok = self._wait_frame(lambda s, f: reader.read_list(f) is not None, tries=8)
            lst = reader.read_list(frame) if ok else None
            if lst is None:
                return None
            if lst["tab"] in ("Items", None):
                self.inv_count = len(lst["items"])
                self._note_tab("Items", lst["items"])
                if not peeked and "Equip" not in self.enchants.tabs:
                    peeked = True
                    self.controller.send_key("Tab", delay=0.1)        # peek at Equip, then cycle back
                    self._wait_frame(lambda s, f: (reader.read_list(f) or {}).get("tab") not in ("Items", None), tries=6)
                    continue
                return lst
            self._note_tab(lst["tab"], lst["items"])
            self.controller.send_key("Tab", delay=0.1)            # [tab/+] cycles Items | Equip | Brands
        return None

    def _scan_enchantments(self):
        """Open the inventory just to refresh the enchantment record, then close it."""
        self._enchant_scan_step = self.steps
        self._enchant_dirty = False
        self.enchants.invalidate()
        self._open_inventory()
        self._finish_inventory()

    def _enchant_check(self, state, action_str, new_lines):
        """Re-read the inventory when it may have gained or improved an item."""
        if state.get("screen_type") != "GAMEPLAY":
            return
        enchanted_now = any(self.enchants.is_enchant_message(l) for l in new_lines)
        picked_up = action_str == "PICKUP" and bool(new_lines)
        if not (enchanted_now or picked_up or self._enchant_dirty):
            return
        if not enchanted_now and self.steps - self._enchant_scan_step < self.enchant_scan_gap:
            return
        self._scan_enchantments()

    def _take_enchant_reward(self):
        r, self._pending_enchant_reward = self._pending_enchant_reward, 0.0
        r, self._pending_bonus = r + self._pending_bonus, 0.0
        return r

    def _item_detail(self, item, refresh=False):
        """Press the item's key, read its detail dialog, close it again. Cached by name."""
        reader = self._inv_reader()
        if item["name"] in self._item_cache and not refresh:
            return self._item_cache[item["name"]]
        self.controller.send_key(item["key"], delay=0.1)
        state, frame, ok = self._wait_frame(lambda s, f: reader.read_detail(f) is not None, tries=6)
        detail = reader.read_detail(frame) if ok else None
        if detail:
            self._item_cache[item["name"]] = detail
            self.controller.send_key("Escape", delay=0.1)           # close the detail, keep the list
            time.sleep(0.15)
        return detail

    @staticmethod
    def _gear_score(detail, kind):
        if kind == "weapon" and "atk" in detail:
            return (detail["atk"][0] + detail["atk"][1]) / 2.0 + detail.get("hit", 0)
        if kind == "armor" and "ac" in detail:
            return float(detail["ac"])
        return None

    def _finish_inventory(self):
        state, frame = self.parser.process_frame()
        state, frame = self._clear_prompts(state, frame)
        state, frame = self._close_menus(state, frame)
        self._last_screen_type = state.get("screen_type", "GAMEPLAY")

    def _equip_best(self):
        disp = os.environ.get("DISPLAY", ":99")
        lst = self._open_inventory()
        if not lst:
            print(f"[Env {disp}] EQUIP_BEST: inventory did not open", flush=True)
            return False
        best = None
        for item in lst["items"]:
            if item["kind"] not in ("weapon", "armor"):
                continue
            detail = self._item_detail(item)
            if not detail or "u" not in detail["hotkeys"] or detail["level_too_low"]:
                continue
            score = self._gear_score(detail, item["kind"])
            if score is not None and score > self.equipped_score[item["kind"]] and (best is None or score > best[0]):
                best = (score, item, detail)
        done = False
        if best:
            score, item, detail = best
            print(f"[Env {disp}] equipping {item['name']} ({item['kind']} score {score:g} > "
                  f"{self.equipped_score[item['kind']]:g})", flush=True)
            self.controller.send_key(item["key"], delay=0.1)
            time.sleep(0.2)
            self.controller.send_key("u", delay=0.1)
            self.equipped_score[item["kind"]] = score
            self._item_cache.clear()                  # letters and equipped state have changed
            self.enchants.invalidate()                # the Items/Equip split changed
            self._enchant_dirty = True
            done = True
        self._finish_inventory()
        return done

    def _drop_worst_armor(self):
        disp = os.environ.get("DISPLAY", ":99")
        lst = self._open_inventory()
        if not lst:
            return False
        spare = []
        for item in lst["items"]:
            if item["kind"] != "armor":
                continue
            detail = self._item_detail(item)
            if detail and "d" in detail["hotkeys"]:
                spare.append((detail.get("ac", 0), item))
        done = False
        if spare:
            ac, item = min(spare, key=lambda t: t[0])
            print(f"[Env {disp}] dropping spare armour {item['name']} (AC {ac})", flush=True)
            self.controller.send_key(item["key"], delay=0.1)
            time.sleep(0.2)
            self.controller.send_key("d", delay=0.1)
            time.sleep(0.2)
            self._item_cache.pop(item["name"], None)
            self.enchants.invalidate()
            self._enchant_dirty = True
            done = True
        self._finish_inventory()                      # answers "Offer your X to the God of Pantsu?" if shown
        return done

    SKIP_USE = ("Steel Egg", "Life Seed")

    @staticmethod
    def _inventory_signature(lst):
        return tuple(sorted((str(item.get("key", "")), str(item.get("name", "")),
                             str(item.get("kind", "")), str(item.get("qty", 1)))
                            for item in lst["items"]))

    def _consumables_after_attempt(self, lst, cons):
        """Do not retry an item when the last attempt left the inventory untouched."""
        signature = self._inventory_signature(lst)
        previous = getattr(self, "_use_attempt", None)
        if previous and previous["signature"] == signature:
            cons = [item for item in cons if item["name"] != previous["name"]]
        return cons, signature

    def _identify_target(self, state, frame):
        """Complete Identify Toy's tab-less item menu, returning the latest screen.

        Identify is reusable, so pressing its Play hotkey without choosing a target
        leaves the inventory unchanged and invites a retry loop.  The game lists
        only eligible targets; choose the first one, but never the Identify toy
        itself.  If the selection does not change that menu, cancel just this
        dialog and let the no-op retry guard handle the attempt.
        """
        if state.get("screen_type") != "MODAL":
            return state, frame
        if "identify which item" not in (state.get("modal_text") or "").lower():
            return state, frame
        lst = self._inv_reader().read_target_list(frame)
        items = [it for it in (lst or {}).get("items", []) if it["name"] != "Identify"]
        if not items:
            return state, frame
        target = items[0]
        disp = os.environ.get("DISPLAY", ":99")
        print(f"[Env {disp}] Identify: selecting target {target['name']}", flush=True)
        self.controller.send_key(target["key"], delay=0.1)
        time.sleep(0.3)
        new_state, new_frame = self.parser.process_frame()
        if (new_state.get("screen_type") == "MODAL"
                and "identify which item" in (new_state.get("modal_text") or "").lower()):
            self.controller.send_key("Escape", delay=0.1)
            time.sleep(0.15)
            new_state, new_frame = self.parser.process_frame()
            print(f"[Env {disp}] Identify target selection had no effect; cancelled", flush=True)
        return new_state, new_frame

    def _use_item(self):
        """Use the next consumable (round-robin) with its 'u' hotkey."""
        disp = os.environ.get("DISPLAY", ":99")
        lst = self._open_inventory()
        if not lst:
            return False
        crystals = [it for it in lst["items"] if "crystal" in it["name"].lower()]
        cons = [it for it in lst["items"] if it["kind"] == "consumable" and not it["name"].startswith(self.SKIP_USE)
                and "crystal" not in it["name"].lower()]
        if crystals and self.stairs_locked:
            cons = crystals                          # a crystal opens a locked descent; use it only for that
        ailing = any(a in s.lower() for s in getattr(self, "active_statuses", []) for a in ("rash", "weak"))
        medicine = [it for it in lst["items"] if "medicine" in it["name"].lower()]
        if medicine and ailing and not (crystals and self.stairs_locked):
            cons, self._use_index = medicine, 0       # strategy.txt: medicine heals Weak and Rash
        cons, signature = self._consumables_after_attempt(lst, cons)
        done = False
        if cons:
            item = cons[self._use_index % len(cons)]
            self._use_index += 1
            detail = self._item_detail(item, refresh=True)
            if detail and "u" in detail["hotkeys"]:
                self._use_attempt = {"name": item["name"], "signature": signature}
                self.controller.send_key(item["key"], delay=0.1)     # the detail was closed again
                time.sleep(0.2)
                self.controller.send_key("u", delay=0.1)
                time.sleep(0.3)
                print(f"[Env {disp}] used {item['name']} ({detail['hotkeys']['u']})", flush=True)
                self.enchants.invalidate()            # an enchant scroll changes an item's name
                self._enchant_dirty = True
                done = True
                # An item that needs a target (identify, enchant...) leaves a list open: record it
                state, frame = self.parser.process_frame()
                if item["name"] == "Identify":
                    state, frame = self._identify_target(state, frame)
                if state.get("screen_type") == "INVENTORY" and self._inv_reader().read_list(frame):
                    try:
                        save_image(f"{log_dir()}/use_{disp.replace(':', '')}_{item['name'].replace(' ', '_')}.png", frame)
                        print(f"[Env {disp}] {item['name']} may need a target" + ("; frame saved for review" if images_enabled() else ""), flush=True)
                    except Exception:
                        pass
        self._finish_inventory()
        return done

    def _wait_dialog(self, rect, needle, tries=6):
        """Poll one screen rectangle with the glyph reader until it contains `needle`."""
        x, y, w, h = rect
        for _ in range(tries):
            time.sleep(0.08)
            frame = self.parser.capture()
            rows = self.parser.glyphs.read_rows(frame, x, y, w, h)
            lines = [self.parser.glyphs.row_text(r) for r in rows]
            if any(needle in ln for ln in lines):
                return lines
        return None

    THROW_LIST_RECT = (33 * 30, 3 * 36, 27 * 30, 26 * 36)
    THROW_AIM_RECT = (6 * 30, 19 * 36, 40 * 30, 10 * 36)
    THROW_ITEM_RX = re.compile(r"^\|?\s*([a-z]) (\S) (.+?)\s*\|?$")

    def _throw(self):
        """t -> choose an item (Steel Egg first) -> the game auto-targets an enemy -> Enter.

        Nothing is pressed without a monster in view, and Enter is only sent once the targeting
        dialog has actually been read."""
        disp = os.environ.get("DISPLAY", ":99")
        if not F.scan(self.prev_map)["monsters"]:
            return False
        self.controller.send_key("t", delay=0.05)
        lines = self._wait_dialog(self.THROW_LIST_RECT, "Throw what")
        if not lines:
            return False                      # nothing throwable; any other dialog is handled by step()
        items = [m.groups() for m in map(self.THROW_ITEM_RX.match, lines) if m]
        if not items:
            self.controller.send_key("Escape", delay=0.1)
            return False
        key, _, name = next((i for i in items if i[2].startswith("Steel Egg")), items[0])
        self.controller.send_key(key, delay=0.05)
        if not self._wait_dialog(self.THROW_AIM_RECT, "Confirm"):
            self.controller.send_key("Escape", delay=0.1)
            return False
        self.controller.send_key("Return", delay=0.1)
        print(f"[Env {disp}] threw {name}", flush=True)
        self.enchants.invalidate()
        return True

    def _offer_if_ready(self, state, frame):
        """"Pee right here?" only appears when the player presses p with a full bladder, so press it
        when standing on an altar that wants urine. At most twice per floor if nothing comes of it."""
        if not (state.get("screen_type") == "GAMEPLAY" and self.altar_requirement == "urine"
                and not self.altar_done and (state.get("ui") or {}).get("bladder")
                and self.offer_tries < 2 and F.scan(state.get("map") or [])["player_on_altar"]):
            return state, frame
        self.offer_tries += 1
        self.under_tile = "_"
        print(f"[Env {os.environ.get('DISPLAY', ':99')}] on the altar with a full bladder: pressing p", flush=True)
        self.controller.send_key("p", delay=0.1)
        time.sleep(0.15)
        state, frame = self.parser.process_frame()
        return self._clear_prompts(state, frame)

    def _prompt_yes(self, state):
        """Which dialogs are answered Yes. Everything else gets No."""
        kind = state.get("prompt_kind")
        if kind == "use_crystal":                    # "Use the crystal?" opens a locked descent
            return True
        if kind == "pee":                            # "Pee right here?": only as an offering the altar asked for
            return (self.under_tile in ("_", "\\") and self.altar_requirement == "urine"
                    and not self.altar_done)
        if kind == "altar_offer":                    # "Offer your Ragged Skirt to the God of Pantsu?"
            return self.altar_offer == "yes"
        if kind == "altar_noise":                    # "Pray to the god of noise?" -> the whole floor wakes up
            return self.altar_noise == "yes" and self.prev_hp >= 0.6 * max(1, self.prev_max_hp)
        return False

    @staticmethod
    def _known_prompt(state):
        return state.get("screen_type") == "OVERWRITE_SAVE" or state.get("prompt_kind") in (
            "collect_items", "use_crystal", "pee", "altar_offer", "altar_noise")

    def _clear_prompts(self, state, frame):
        """Answer any "<question>? Yes or No" dialog with No before doing anything else.

        The orange N is the hotkey. If a plain 'n' does not close it we escalate
        (shift-N, then Escape) so a worker can never sit on a dialog forever.
        """
        disp = os.environ.get("DISPLAY", ":99")
        attempts = 0
        while state.get("screen_type") in ("YES_NO_PROMPT", "OVERWRITE_SAVE") and attempts < 8:
            text = state.get("prompt_text", "")
            if state.get("screen_type") == "OVERWRITE_SAVE":
                text = text or "overwrite last save"
            if attempts == 0:
                answer = "Yes" if self._prompt_yes(state) else "No"
                print(f"[Env {disp}] Prompt '{text}' -> answering {answer}", flush=True)
                if not self._known_prompt(state) and text not in self._prompt_seen:
                    self._prompt_seen.add(text)
                    try:
                        d = disp.replace(":", "")
                        save_image(f"{log_dir()}/prompt_{d}_{len(self._prompt_seen)}.png", frame)
                        print(f"[Env {disp}] Unknown yes/no prompt" + (" saved for review" if images_enabled() else ""), flush=True)
                    except Exception:
                        pass
            yes = self._prompt_yes(state)
            keys = self.PROMPT_KEYS_YES if yes else self.PROMPT_KEYS
            self.controller.send_key(keys[attempts % len(keys)], delay=0.1)
            time.sleep(0.15)
            state, frame = self.parser.process_frame()
            attempts += 1
        if state.get("screen_type") == "MODAL" and "portal splits" in (state.get("modal_text") or "").lower():
            print(f"[Env {disp}] The portal splits -> choosing {self.portal_choice}", flush=True)
            self.controller.send_key(self.portal_choice, delay=0.1)
            time.sleep(0.3)
            state, frame = self.parser.process_frame()
        return state, frame

    # ------------------------------------------------------------------ reward helpers
    @staticmethod
    def _base_glyph(cell):
        for suffix in ("_alerted", "_lusted"):
            if cell.endswith(suffix):
                return cell[: -len(suffix)]
        return cell

    def _track_under(self, action_str, prev_map):
        """Remember what the player stands on.

        The map is centred on the player, so the cell at the player's position is always '@'.
        The tile underneath is the one the player stepped onto: the cell next to '@' in the
        direction of the move, read from the frame *before* the move. A wall or a monster in
        the way means no move happened (attack / bump), so the old tile stays.
        """
        if action_str not in MOVES or not prev_map:
            return
        px, py = self._find_player(prev_map)
        if px < 0:
            return
        dx, dy = MOVES[action_str]
        tx, ty = px + dx, py + dy
        if not (0 <= ty < len(prev_map) and 0 <= tx < len(prev_map[0])):
            return
        target = self._base_glyph(prev_map[ty][tx])
        if target in WALL_GLYPHS or (target.isalpha() and target not in ("f",)):
            return
        self.under_tile = target

    # Wording seen in the game (screenshots): "::You kneel to pray:: *demanding voice* She yearns for death."
    # then, once a monster dies on the altar: "The goddess accepts the death of Bat." / "Purity obtained x1."
    # Only the "death" demand has been seen; any other word after "yearns for" is stored and logged.
    PRAY_RX = re.compile(r"kneel to pray", re.I)
    DEMAND_RX = re.compile(r"(?:yearns? for|desires?|demands?) (?:a |an |the )?(?:fresh )?([a-z]+)", re.I)   # death / underpants / noise / urine
    ACCEPT_RX = re.compile(r"goddess accepts the death of ([A-Za-z' -]+)", re.I)

    def _note_altar_text(self, text):
        """Altar dialog / message -> reward. Called once per distinct dialog text."""
        disp = os.environ.get("DISPLAY", ":99")
        reward = 0.0
        flat = " ".join(ln for ln in clean_lines(text) if ln)
        if self.PRAY_RX.search(flat) and self.prayers < 3:
            self.prayers += 1
            reward += self.r_pray
        m = self.DEMAND_RX.search(flat)
        if m and self.altar_requirement != m.group(1).lower():
            self.altar_requirement = m.group(1).lower()
            self.altar_done = False
            print(f"[Env {disp}] altar demands: {self.altar_requirement}", flush=True)
        m = self.ACCEPT_RX.search(flat)
        if m:
            reward += self.r_altar_death
            self.altar_done = True
            print(f"[Env {disp}] altar accepted the death of {m.group(1).strip()} (+{self.r_altar_death:.0f})", flush=True)
        return reward

    def _note_modal(self, state):
        """A dialog is open: examine cards teach the monster book, altar dialogs pay out. Returns reward."""
        text = state.get("modal_text") or ""
        if not text or text == self._last_modal:
            return 0.0
        self._last_modal = text
        card = state.get("examine")
        if card and self.monsters.record(card, card.get("glyph")):
            print(f"[Env {os.environ.get('DISPLAY', ':99')}] learned monster {card['name']}: hp {card['hp']} "
                  f"atk {card['atk']} ac {card.get('ac')} hit {card.get('hit')}", flush=True)
        reward = self._note_altar_text(text)
        if "pleased with your offering" in " ".join(clean_lines(text)).lower():
            self.altar_done = True
        flat = " ".join(ln for ln in clean_lines(text) if ln)
        if "barrier fades" in flat.lower() and not getattr(self, "floor_unlocked", False):
            self.floor_unlocked, self.stairs_locked, self.descend_noops = True, False, 0
            reward += self.r_unlock
            print(f"[Env {os.environ.get('DISPLAY', ':99')}] barrier faded, descent unlocked (+{self.r_unlock:.0f})", flush=True)
        for rx, value, name in self.EVENT_RULES:               # "The god is pleased by your offering." etc.
            if rx.search(flat):
                reward += value
                print(f"[Env {os.environ.get('DISPLAY', ':99')}] event {name}: {flat[:60]!r} ({value:+.1f})", flush=True)
        return reward

    def _note_descend(self, action_str, before_sig):
        """A locked descent prints nothing and does not react. So: pressing descend while standing on the stairs
        and seeing the screen stay exactly the same, twice in a row, means the stairs are locked (a crystal has to
        be collected and used). Any change on screen (a new floor, a monster moving) resets the count."""
        if action_str != "DESCEND":
            return
        if self.under_tile != ">":
            self.descend_noops = 0
            return
        if before_sig is not None and self.parser.last_frame_hash == before_sig:
            self.descend_noops += 1
            if self.descend_noops >= 2 and not self.stairs_locked:
                self.stairs_locked = True
                print(f"[Env {os.environ.get('DISPLAY', ':99')}] descent locked (no reaction to descend on the stairs)"
                      f"{'; a crystal is in the bag' if self.crystals else '; find a crystal'}", flush=True)
        else:
            self.descend_noops = 0

    def _voyeur_event(self, event, depth=None, previous_depth=None):
        """Emit observed dungeon events without changing gameplay or rewards."""
        terminal = event in ("death", "victory", "terminal_unknown", "truncated")
        if terminal and getattr(self, "_voyeur_terminal_logged", False):
            return
        if terminal:
            self._voyeur_terminal_logged = True
        if depth is None:
            depth = self.best_floor
        display = os.environ.get("DISPLAY", ":99")
        extra = "" if previous_depth is None else f" previous_depth={previous_depth}"
        print(f"[VOYEUR] event={event} worker={display} depth={depth}"
              f" step={getattr(self, 'steps', 0)}{extra}", flush=True)

    def _floor_progress(self, ui, curr_map):
        """Depth and exploration reward. Both are high-water marks, so they cannot be farmed."""
        reward = 0.0
        floor = ui.get("floor", self.best_floor)
        if ui.get("valid") and "area" in ui:
            # Labs / Ward restart their numbering at 1: count them on from the depth where they were entered.
            offsets = self.__dict__.setdefault("_area_offset", {"Hall": 0})
            self.area = ui["area"]
            floor += offsets.setdefault(self.area, self.best_floor)
        if self.best_floor < floor <= self.best_floor + self.max_floor_jump:
            if self._floor_pending == floor:          # same reading twice in a row: not an OCR slip
                reward += self.r_depth * (floor - self.best_floor)
                print(f"[Env {os.environ.get('DISPLAY', ':99')}] new floor {floor} (+{reward:.0f})", flush=True)
                self._voyeur_event("descent", floor, self.best_floor)
                self.best_floor = floor
                self._floor_pending = None
                self._new_floor_trackers()
                self.under_tile = " "
            else:
                self._floor_pending = floor
        else:
            self._floor_pending = None
        self.floor_steps += 1
        known = sum(1 for row in curr_map for c in row if c != " ")
        if self.floor_known_best < 0:
            self.floor_known_best = known
        elif known > self.floor_known_best:
            reward += self.r_explore * (known - self.floor_known_best)
            self.floor_known_best = known
        if not self.stairs_seen_floor and any(self._base_glyph(c) == ">" for row in curr_map for c in row):
            self.stairs_seen_floor = True
            reward += self.r_stairs_seen
        return reward

    def _perf_report(self):
        pf = self.perf
        if pf["n"] and pf["n"] % 100 == 0:
            n = pf["n"]
            ocr = getattr(self.parser, "ocr", None)
            extra = (f" ocr calls={ocr.calls} cache_hits={ocr.hits} ocr_ms/step={ocr.seconds / n * 1000:.0f}"
                     if ocr else "")
            print(f"[Perf {os.environ.get('DISPLAY', ':99')}] avg ms/step over {n}: key={pf['key']/n*1000:.0f} "
                  f"settle={pf['settle']/n*1000:.0f} perceive={pf['perceive']/n*1000:.0f} "
                  f"macro={pf['macro']/n*1000:.0f}{extra}", flush=True)

    def _settle(self, before_sig, min_wait=0.04, max_wait=0.25):
        """Wait for the screen to change after a key instead of sleeping a fixed time."""
        t0 = time.time()
        time.sleep(min_wait)
        while time.time() - t0 < max_wait:
            if before_sig is None or self.parser.frame_signature() != before_sig:
                return
            time.sleep(0.03)

    MACROS = ("EQUIP_BEST", "DROP_WORST_ARMOR", "USE_ITEM", "THROW", "EXAMINE")

    VICTORY_RX = re.compile(r"victory|congratulation|you win|you won|the end\b|ending|escaped", re.I)

    def _is_victory(self, state, frame):
        """The victory screen of Monster Lily has not been captured yet: any non-gameplay screen whose text reads
        like an ending counts. OCR is rate-limited (one look per 10 such frames)."""
        self._unk_count = getattr(self, "_unk_count", 0) + 1
        if self._unk_count % 10 != 1 or frame is None:
            return False
        try:
            text = self.parser._extract_text(frame, psm=6)
        except Exception:
            return False
        return bool(self.VICTORY_RX.search(text or ""))

    def _examine(self, max_tabs=8):
        """x opens 'Examine <thing>?' on the nearest thing; Tab cycles; Enter shows its card (HP / ATK / AC / HIT),
        which _note_modal stores in the monster book. Prefers a monster the book does not know yet. Bounded."""
        self.controller.send_key("x", delay=0.15)
        for _ in range(max_tabs):
            state, _ = self.parser.process_frame()
            text = (state.get("modal_text") or state.get("prompt_text") or "")
            m = re.search(r"Examine (.+?)\?", text)
            if not m:
                break
            name = m.group(1).strip()
            known = self.monsters.get(name.lower()) is not None if hasattr(self.monsters, "get") else False
            if not known and "item pile" not in name.lower():
                self.controller.send_key("Return", delay=0.2)
                state, _ = self.parser.process_frame()
                self._note_modal(state)
                break
            self.controller.send_key("Tab", delay=0.1)
        for _ in range(3):                                # close card / prompt; only while something is open
            state, _ = self.parser.process_frame()
            if state.get("screen_type") not in ("MODAL", "YES_NO_PROMPT", "INVENTORY"):
                break
            self.controller.send_key("Escape", delay=0.1)

    def step(self, action_idx):
        step_start_time = time.time()
        self.steps += 1
        action_str = self.action_map.get(action_idx, "WAIT")
        self._last_action = action_str
        prev_map = self.prev_map
        before_sig = self.parser.last_frame_hash

        t0 = time.time()
        # Boomer controls: vi keys move the character (h left, j down, k up, l right; y u b n diagonals).
        # They are also hotkeys in menus and prompts (h = Help, y / n = Yes / No), so movement is only sent in
        # plain gameplay. Numpad 5 is mapped to Rest in the settings.
        keys = {"WAIT": "space", "DESCEND": "greater", "PICKUP": "g", "PEE": "p", "OPEN_INV": "i", "REST": "KP_5"}
        moves = {"UP": "k", "DOWN": "j", "LEFT": "h", "RIGHT": "l"}
        if action_str == "DESCEND" and self.under_tile == ">":
            keys["DESCEND"] = "space"                     # the portal prompt says "[space]: Descend"
        if action_str in keys:
            self.controller.send_key(keys[action_str])
        elif action_str in moves:
            if self._last_screen_type == "GAMEPLAY":
                self.controller.send_key(moves[action_str])
        elif action_str == "EXAMINE":
            if self._last_screen_type == "GAMEPLAY":
                self._examine()
        elif action_str in DIAGONALS:
            # y / n answer prompts and u / b are item hotkeys: only send them during plain gameplay
            if self._last_screen_type == "GAMEPLAY":
                self.controller.send_key(self.diagonal_keys[action_str])
        elif action_str == "CANCEL":
            # In gameplay Escape opens the Save-and-Quit confirmation ("Overwrite last
            # save?"), so only send it when a menu/dialog is actually open.
            if self._last_screen_type in ("MODAL", "INVENTORY"):
                self.controller.send_key("Escape")
        elif action_str == "EQUIP_BEST":
            self._equip_best()
        elif action_str == "DROP_WORST_ARMOR":
            self._drop_worst_armor()
        elif action_str == "USE_ITEM":
            self._use_item()
        elif action_str == "THROW":
            if self._last_screen_type == "GAMEPLAY":
                self._throw()
        t1 = time.time()

        if action_str not in self.MACROS:
            self._settle(before_sig)
        t2 = time.time()
        state, frame = self.parser.process_frame()
        state, frame = self._clear_prompts(state, frame)
        state, frame = self._wait_out_loading(state, frame)
        state, frame = self._offer_if_ready(state, frame)
        t3 = time.time()
        pf = self.perf
        pf["n"] += 1
        pf["macro" if action_str in self.MACROS else "key"] += t1 - t0
        pf["settle"] += t2 - t1
        pf["perceive"] += t3 - t2
        self._perf_report()

        if state.get("screen_type") in ("UNKNOWN",) + self.TERMINAL_SCREENS and self._is_victory(state, frame):
            print(f"[Env {os.environ.get('DISPLAY', ':99')}] VICTORY screen (step {self.steps})", flush=True)
            self._voyeur_event("victory")
            state["screen_type"] = "VICTORY"
            return state, float(os.environ.get("R_VICTORY", "500")), True, {"outcome": "victory", "floor": self.best_floor}
        if state.get("screen_type") in self.TERMINAL_SCREENS:
            self._voyeur_event("terminal_unknown")
            disp = os.environ.get("DISPLAY", ":99")
            print(f"[Env {disp}] Episode ended on {state['screen_type']} "
                  f"(step {self.steps}, after {self._last_action}) - treating as death.", flush=True)
            return state, -200.0, True, {"terminal_screen": state["screen_type"], "floor": self.best_floor, "outcome": "death"}
        self._last_screen_type = state.get("screen_type", "GAMEPLAY")
        if state.get("screen_type") == "GAMEPLAY":
            self.learner.observe(state, frame, self.steps)
            state["legend_matches"] = self.learner.matches_for(state.get("enemy_legend"))

        # --- HEARTBEAT & SCREENSHOT ---
        if self.steps % 25 == 0:
            display_id = os.environ.get("DISPLAY", ":99").replace(":", "")
            print(f"[Env {display_id}] step {self.steps}: {time.time() - step_start_time:.2f}s/step, "
                  f"screen={state.get('screen_type', 'UNKNOWN')}")
            if self.steps % 200 == 0 and frame is not None:
                save_image(f"{log_dir()}/progress_{display_id}_step_{self.steps}.png", frame)

        reward = 0.0
        done = False
        if state["screen_type"] != "INVENTORY":
            self._inv_streak = 0

        if state["screen_type"] == "DEATH":
            self._voyeur_event("death")
            reward = -200.0
            done = True
            self._death_outcome = True

        elif state["screen_type"] == "MODAL":
            # Since Escape closes inventory and modals, this breaks any loop.
            reward = -0.1 + self._note_modal(state)   # small cost for dialogs, altar dialogs pay out
            says_space = "[space]" in (state.get("modal_text") or "")
            self.controller.send_key("space" if says_space else "Escape")

        elif state["screen_type"] == "INVENTORY":
            # The inventory may stay open while the policy works in it (equip, altar drop,
            # Feisty zine); it is forced shut after INV_MAX_STEPS steps in a row.
            self._inv_streak += 1
            reward = self.r_inv_step
            seen = self._inv_reader().read_list(frame)
            if seen and seen.get("tab") in ("Items", "Equip"):
                self._note_tab(seen["tab"], seen["items"])
            if self._inv_streak > self.inv_max_steps:
                print(f"[Env {os.environ.get('DISPLAY', ':99')}] Inventory open for {self._inv_streak} steps; closing it.", flush=True)
                state, frame = self._close_menus(state, frame)
                self._inv_streak = 0
                reward = self.r_inv_forced

        elif state["screen_type"] == "GAMEPLAY":
            ui = state.get("ui", {})
            hud_ok = ui.get("valid", True)      # False: the HUD could not be read, ui holds defaults
            curr_hp = ui.get("hp", self.prev_hp) if hud_ok else self.prev_hp
            curr_max = ui.get("max_hp", self.prev_max_hp) if hud_ok else self.prev_max_hp
            curr_lvl = ui.get("level", self.prev_level) if hud_ok else self.prev_level

            self.active_statuses = state.get("statuses", [])
            self.has_rash = any("rash" in s.lower() for s in self.active_statuses)
            self.has_purity = any("purity" in s.lower() for s in self.active_statuses)
            self.is_detected = ui.get("detected", False)

            curr_map = state.get("map", [])
            self._track_under(action_str, prev_map)
            if F.scan(curr_map)["player_on_altar"]:        # the ring of ornaments says so even if the move was not seen
                self.under_tile = "_"
            px, py = self._find_player(curr_map)
            new_lines = [l for l in (state.get("message_log") or []) if l not in self._last_msgs]
            if any("[space]: Descend" in l for l in (state.get("message_log") or [])):
                self.under_tile = ">"
            if hud_ok:
                self.bladder_ready = bool(ui.get("bladder"))
                held = bool(ui.get("crystal"))
                if held or self._hud_crystal:
                    self.crystals, self._hud_crystal = int(held), held
            if any("picked up a crystal" in l.lower() for l in new_lines) and not self.crystal_rewarded:
                self.crystal_rewarded = True
                reward += self.r_crystal
            self._note_descend(action_str, before_sig)

            if px != -1 and py != -1:
                under = self.under_tile
                if under in ("_", "\\"):                       # standing on an altar
                    if not self.altar_visited:
                        self.altar_visited = True
                        reward += self.r_altar_visit
                if action_str == "WAIT" and under in ("f", "{") and self.fountain_uses < self.fountain_cap:
                    self.fountain_uses += 1
                    reward += self.r_fountain

                if curr_hp < (curr_max * 0.5):
                    for ax, ay in [(px + dx, py + dy) for n, (dx, dy) in MOVES.items()]:
                        if 0 <= ay < len(curr_map) and 0 <= ax < len(curr_map[0]) and curr_map[ay][ax].endswith("_alerted"):
                            reward -= 2.0

            reward += self._floor_progress(ui, curr_map)

            if self.has_rash:
                reward -= 1.0
            if self.has_purity:
                reward += 0.5
            if curr_lvl > self.prev_level:
                reward += 50.0
            if curr_max > self.prev_max_hp:
                reward += 30.0
            if curr_hp < self.prev_hp:
                reward -= self.r_hp_loss * (self.prev_hp - curr_hp) / max(1, curr_max)
            if self.is_detected:
                reward -= 0.5
            reward -= 0.05

            self.prev_hp, self.prev_max_hp, self.prev_level = curr_hp, curr_max, curr_lvl
            self.prev_map = curr_map

        info = {"enchant_value": self.enchants.best, "floor": self.best_floor, "under": self.under_tile}
        if done and state.get("screen_type") == "DEATH":
            info["outcome"] = "death"
        # the '>' can be outside the map window, so the legend ("> Descent") counts as found too
        if any("descent" in n.lower() for n in (state.get("enemy_legend") or {}).values()):
            self.stairs_listed = True
        if (not done and self.stairs_deadline and self.steps >= self.stairs_deadline
                and self.best_floor == 1 and not (self.stairs_seen_floor or self.stairs_listed)):
            print(f"[Env {os.environ.get('DISPLAY', ':99')}] no stairs found on floor 1 after {self.steps} steps; "
                  "discarding this game and starting a new one", flush=True)
            done = True
            self.truncated = True
            info["truncated"] = True
        if self.steps >= self.max_steps and not done:
            done = True
            self.truncated = True
            info["truncated"] = True          # a time limit, not a death: the wrapper reports it as truncation

        if info.get("truncated"):
            self._voyeur_event("truncated")
        new_lines = [l for l in (state.get("message_log") or []) if l not in self._last_msgs]
        self._enchant_check(state, action_str, new_lines)
        reward += self._event_reward(state)
        reward += self._take_enchant_reward()
        return state, reward, done, info
