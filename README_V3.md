# roguebot v3: one bot, many roguelikes

A ROG-O-MATIC-style bot that plays traditional roguelikes (Rogue, NetHack, Brogue, ADOM) and graphical ones (Cogmind,
Caves of Qud, Rogue Elements, Monster Lily). It learns to play unattended and plays forever: when it dies it starts
again; when it wins it plays a victory chime, stays on the victory screen for 15 seconds, then starts again. It runs on
Linux (bash) and Windows (CMD / PowerShell). Training runs in parallel Docker containers that share the games between them.

The Monster Lily code from v2 (pixel-exact screen reader, altars, inventory macros, `train.py` / `rebuild_bots.sh`)
is still here and is now one adapter among others. `README.md` describes it.

## 1. Quick start

```
pip install -r requirements-play.txt          # play with the rule-based tiers (no torch needed)
pip install -r requirements.txt               # + training (torch, stable-baselines3, sb3-contrib)

./roguebot.sh play --game nethack                              # Linux / bash
roguebot.cmd play --game-dir "D:\Games\Monster Lily"           # Windows / CMD: a game in a given folder
roguebot.cmd play --game monsterlily --sounds C:\bot\sounds    # Steam install found automatically
./roguebot.sh train --game brogue --tier all --steps 300000 --envs 2 --forever
docker compose up -d --build --scale actor=3                   # distributed training (section 6)
./roguebot.sh steam --refresh | games | doctor                 # Steam / game discovery / installed dependencies
```

| Option | Meaning |
|---|---|
| `--game NAME` | `rogue nethack brogue adom cogmind cavesofqud rogueelements monsterlily`, or a profile `.json` |
| `--game-dir DIR` | run the game in this folder (testing environment); the game is recognised from its files when `--game` is omitted |
| `--cmd "..."` | exact command line (overrides the profile) |
| `--sounds DIR` | reaction sounds; **without it the sound routine never runs** |
| `--episodes N` | stop after N games (default: endless) |
| `--victory-pause S` | seconds on the victory screen (default 15) |
| `--models DIR` | trained models (default `./models`, or `$ROGUEBOT_MODELS`) |

## 2. Requirements and where they are met

| Requirement | Where |
|---|---|
| Plays traditional and graphical roguelikes | `roguebot/games/`: `terminal_game.py` (pty + VT100 screen), `graphical.py` (screenshots + learned glyph grid), Monster Lily adapter; profiles in `games/profiles/*.json` |
| Learns unattended, endless cycle (die → restart; win → chime, 15 s, restart) | `core/supervisor.py` |
| Never an endless loop | `core/loop_guard.py` (ladder perturb → replan → escape → restart), a watchdog thread for hung steps, every internal loop is bounded, retries have back-off, and retraining stops escalating after 3 triggers |
| Modded games / new challenges; 590 of 600 identical encounters → retrain (adapted, then from scratch) | `core/encounters.py`, `games/base.py:game_signature`, `training/models.py:resolve_variant` |
| Linux + Windows, bash + CMD | `roguebot/platform/` (xdotool / SendInput scan codes, mss, process trees, winsound / ffplay / paplay), `roguebot.sh`, `roguebot.cmd` |
| Find Steam automatically, cache it | `platform/steam.py` (registry, libraryfolders.vdf, appmanifests; `<cache>/steam.json`, revalidated on every use) |
| Run a game from a folder given on the command line | `--game-dir` |
| Victory chime and reaction sounds from a user folder; none without a folder | `platform/sound.py`, `--sounds` |
| Player is `@` or a smiley | profiles' `player_glyphs`; graphical games: `@` / smiley templates as prior, confirmed by motion |
| Parallel Docker training that shares the games | `roguebot/distributed/` + `docker-compose.yml` |
| Three tiers: 2 recurrent PPO workers + PPO strategist | `core/tiers.py` |
| Monster Lily settings, keys, examine | section 5 |

## 3. Three tiers

```
 Tier 1  STRATEGIST   PPO (MLP)                 EXPLORE | DESCEND | LOOT | FIGHT | RECOVER | FLEE | SPECIAL
            |  every 40-200 steps, at once on interrupts (low HP next to a monster, a monster known to be lethal)
 Tier 2  TACTICIAN    RecurrentPPO (CNN + LSTM)  12 tactics: go to frontier / stairs / item / special, take stairs,
            |  every few steps                  pick up, attack, retreat, rest, interact, examine, use item (+ target)
 Tier 3  EXECUTOR     RecurrentPPO (CNN + LSTM)  the game's keys (8 moves, wait, rest, descend, pick up ...)
```

* Each tier has a rule-based twin. In play, a tier without a trained model uses its rules, so the bot plays from the
  first minute and gets better as tiers are trained. In training, the rules are the teacher of the tier below.
* Training goes bottom-up (`executor` → `tactician` → `strategist`), and later rounds fine-tune the tiers:
  * `ExecutorEnv`: game reward + potential-based tactic shaping (it cannot be farmed);
  * `TacticianEnv`: one step = one tactic run by the frozen executor;
  * `StrategistEnv`: one step = one strategy, plain game reward.
* Observation for every generic game: 10 one-hot planes (21×41 around the player) and 32 scalars plus the previous
  action. The CNN is adaptive-pooled, so a model can be fine-tuned from one game to another.
* Models: `models/<game>/<variant>/{executor,tactician,strategist}.zip`. A variant with no models uses `base`.

## 4. Never stuck, and retraining

**Loop guard** (every step): a *cycle* (≤ 4 distinct screens in 60 steps), a *frozen* screen (25 identical), *stagnation*
(500 steps with no new map cell, floor, level or item), an *action loop* (a short repeated key pattern **and**
repeating states, so a long straight walk does not count), and a *hang* (from the watchdog). Each detection climbs one
rung: `perturb` (6 random moves) → `replan` (the strategy is banned for 150 steps) → `escape` (cancel keys) →
`restart` (new game). Progress resets the ladder. All thresholds are environment variables (`LOOP_*`).

**Encounters**: a monster within 2 cells starts an encounter. It ends when the monster has been out of range for 8 steps
(survived), or when the player dies while engaged (death). *Identical* means the same game variant, monster, depth band
and character-level band. A window of 600 outcomes holding ≥ 590 deaths triggers:

1. `adapt`: fine-tune all tiers, with a curriculum focused on that monster;
2. `scratch`: new networks for that variant (the old files are kept as `.bak`);
3. `avoid`: no more retraining for that key (that would itself be a loop). The strategist treats the monster as lethal
   and flees or descends on sight.

`RETRAIN_WINDOW` / `RETRAIN_DEATHS` change 600 / 590. Locally, requests go to
`<data>/<game>/<variant>/retrain_requests.jsonl` and `train --forever` serves them. In Docker the coordinator counts
deaths from every actor and queues the retrain tasks ahead of the normal curriculum.

**Mods**: a fingerprint of the install (file names, sizes, dates; saves and logs ignored). The first one seen is `base`;
a different one is `mod-<hash>`, with its own statistics, glyph knowledge and models, which start from `base`.

## 5. Monster Lily

* Full screen with the tileset. Movement: **h j k l** (left, down, up, right) and **y u b n** (up-left, up-right,
  down-left, down-right), never the numpad. Movement keys are only sent during plain gameplay, because they are hotkeys
  in menus (`h` = Help, `y`/`n` = Yes/No).
* Settings enforced at startup (`adapters/settings_ocr.py`): Controls **Boomer**, Numpad 5 **Rest**, Auto Pickup
  **Off**, Mature Content **Original**, Icon Graphics **Off**. **SFX and Music are never touched.** The screen is read
  with OCR at any resolution: it was tested on the real 1280×800 screenshot, and on it only `Numpad 5` (Space → Rest)
  differs. Before launch, `options-fullgame.json` gets the unambiguous booleans (auto pickup, icon graphics, full screen),
  and the volumes are kept as they are.
* `REST` = numpad 5; `EXAMINE` = `x`, then Tab through the targets, Enter on an unknown monster. The card goes into the
  monster book, and the dialog is closed with bounded Escape presses.
* Victory: the victory screen has not been captured yet, so any non-gameplay screen whose text reads like an ending
  counts.
* Windows: the same adapter. Input goes through SendInput with scan codes to the game window (found by its process ID),
  the capture is of the window's client area, and the real options file in `%APPDATA%` is used.
* `monster_stats.csv` plus the monsters page of monsterlily.com feed the threat estimates (as in v2).

## 6. Distributed training (Docker)

```
docker compose up -d --build --scale actor=3       # 1 coordinator, 3 actors x ACTOR_SLOTS (3) games, 1 learner
docker compose logs -f learner
curl -s localhost:8765/status -H "X-Token: $ROGUEBOT_TOKEN"
```

* **coordinator**: HTTP/JSON with the task queue (curriculum per game in `TRAIN_GAMES`, plus retrain tasks), the
  registry of actor slots with leases, and global encounter statistics. Its state is in `shared/coordinator.json`.
* **actor**: one Xvfb display and one env server per slot. A game crash is reported as the end of an episode, and the
  env is rebuilt.
* **learner**: takes a task, leases slots, steps them all in parallel through `RemoteVecEnv`, trains, and saves to
  `shared/models`. Actors load the frozen lower tiers from there.
* Timeouts everywhere: leases expire without heartbeats, a dead slot is replaced in the middle of a rollout, and a
  failed task is retried at most 3 times.
* Put `ROGUEBOT_AUTHKEY` and `ROGUEBOT_TOKEN` in a `.env` file. The game folder is mounted read-only from `./game`.
  The image ships `nethack-console`. Windows-only games (Cogmind) need Wine in the image, or local training on Windows.

## 7. Tested here / not tested

Tested (`pytest tests/`, 60 v2 tests plus the v3 tests): Steam discovery and cache on a fake Steam tree, sounds,
key encoding, the terminal emulator, the settings reader on the real screenshot and a convergence simulation (volumes
never pressed), the options-file patch, profiles, install fingerprints, the loop-guard ladder, the 590/600 → adapt →
scratch → avoid rule, the tiers' rules, the supervisor's endless cycle on a fake terminal roguelike (real pty: wins,
victory pause and chime, restarts, a game that will not start), and coordinator + actor slot + wire protocol + global
retrain.

**Not run here** (no network, GPU or Windows in the build machine): torch / SB3 training itself (the code follows the
SB3 / sb3-contrib APIs, untested), the Docker image build, Windows input and capture, the real NetHack / Brogue / ADOM /
Cogmind / Caves of Qud / Rogue Elements binaries (profiles: keys and texts from their documentation; check them), and
Monster Lily live (settings flow, vi-keys, examine, victory text).
