# Patch 2026-12-07

Reward / env (roguebot/adapters/monster_lily_env.py)
- Tile under the player is now tracked (it used to read '@'), so altar and fountain rewards can fire.
  Altar requirement wording ("purity"/"death") is a guess: the first matching message is printed as
  `[Env] altar message ...`, check it against the real text.
- New: +25 per new deepest floor (read twice in a row, max jump 2), +0.02 per newly known map cell
  (per-floor high-water mark), +1 first time stairs are seen. HP loss is proportional (10 x lost/max).
- HUD parse failure no longer looks like "HP 30/30" (ui["valid"]); DRINK (same key as WAIT) removed,
  actions renumbered to 13; time limit returned as truncation.
- Latency: fixed sleeps replaced by "wait until the frame changes" (KEY_DELAY, _settle) and a
  `[Perf]` line every 100 steps (ms per phase + OCR calls/cache hits) to find the real bottleneck.

Perception: glyph dictionary is shared and persistent (data/glyphs_learned.json, mounted volume,
merge-on-save with a file lock, reload when another worker saves).

Learning: gym_wrapper.py (planes + normalised scalars + previous action + goal), RecurrentPPO with CNN
extractor (roguebot/core/policy.py), VecNormalize on rewards, Monitor for ep_rew_mean.

Hierarchy: roguebot/core/hierarchy.py. `train.py --stage worker`, then `--stage manager --worker
models/worker_final.zip`; `watch.py` plays either (heuristic manager by default).

Cleanup: main.py / lifecycle.py / rl_agent.py moved to legacy/; tests run under pytest.
Old checkpoints are incompatible (new observation and action space).

Entry points: ./rebuild_bots.sh [worker|manager|flat|flat-nomem|watch|shell|test|build] (no argument = menu);
docker-compose.yml takes the command from BOT_CMD; teacher.txt documents each. The script no longer prunes
every container/image/network on the machine unless PRUNE=1. train.py / watch.py explain that they must run in Docker
instead of crashing on a missing module.

Startup diagnostics: train.py prints each phase ([Training] starting workers / building model / first reset /
training) and repeats "still: <phase> (Ns)" every 30 s; env.reset prints "[Env :99] reset: launching the game".
Dockerfile now ships compiled bytecode (torch imports were uncached in every fresh container).
Stall diagnostics: faulthandler dumps every STALL_DUMP_S (90) s until training starts and on SIGUSR1; teacher.txt has the host-side commands.
Fix: model build hung in torch.nn.init.orthogonal_ (QR) on the user's CPU; ortho_init off by default (ORTHO_INIT=1), torch self-test line, TORCH_THREADS.
Torch CPU hang (self-test stuck 9+ min): roguebot/core/torch_env.py probes thread/kernel settings in subprocesses with a timeout, applies the first that works (cached in data/torch_env.json); ./rebuild_bots.sh probe prints the table.
README.md added (architecture, rewards, hierarchy, troubleshooting, 2M-step time estimate from the first real run).

Screenshots update (altars, monsters, noise):
- Real altar flow wired in (pray -> demand -> kill on altar / offer skirt / noise prayer), purity count, noise bar.
- Examine cards parsed (name, HP, ATK, AC, HIT, attacks) and recorded in monster_stats.json (+ learned at run time);
  threat of nearby monsters is in the observation. Digit and 'Ħ' monsters are now monsters.
- Fixed: dialogs were invisible at full HP (HP bar fooled the frame detector); a crowd of alerted monsters was read
  as the SETTINGS screen (episode ended as a 'death'); the red noise prompt was not seen as a prompt; the game area
  of screenshots with black bars / a taskbar is now found; seed glyph for the purity bullet was wrong.
- tools/harvest_glyphs.py + tools/glyph_truth.json; tests/test_screenshots.py with 30 fixtures.
- Locked descents / crystals: handled by flag + USE_ITEM preference; message wording still to be captured.

Locked descents corrected: they print nothing, so detection is behavioural (descend on stairs, screen unchanged, twice); crystal pickup +3 once per floor, crystal use +5; the 'locked'/'unlock' message rules were removed.

Death altar zone: a kill counts on the altar tile or any of its 8 neighbours. The ring of ornaments (U+E000) and the altar tile ('_', previously read as a wall) are now in the glyph seed
(tools/learn_cells.py); features.scan deduces the 3x3 zone from the ring even when something hides the tile; stepping onto an altar now registers (under_tile); two more observation scalars
(monster in the altar zone, standing on an altar) and a 'altar_ring' map plane; ALTAR-goal shaping heads for a monster inside the zone while a death demand is pending. 49 tests.

Knowledge export: game_rules.json (source of truth for rules/mechanics), tools/export_knowledge.py, tools/import_knowledge.py, ./rebuild_bots.sh export; deterministic hash-stamped bundle, scrubbed of machine-specific strings, legacy knowledge.json conflicts flagged. 54 tests.

# Patch 2026-12-10

- Actions 13-17: diagonals (y u b n) and THROW. 18 actions: checkpoints from 13 actions no longer load.
- Speed: map tiles behind the HUD were sent to Tesseract. HUD rows are now OCR'd only when mostly readable, the legend ignores
  tiles, HUD text is read on the fixed grid, inventory / dialog classification no longer uses OCR, and the unused inventory OCR
  is gone. Offline on 11 real gameplay frames (cold OCR cache): ~370 ms -> ~100 ms per frame, 3.3 -> 0.5 OCR calls.
  [Perf] now prints ocr_ms/step. Not yet measured in a live run.
- Locked descents: "Use the crystal?" was answered No; now Yes. Carried crystal read from the top bar. "The portal splits"
  is answered (PORTAL_CHOICE). DESCEND sends space on a portal. "Labs N" / "Ward N" count on from the depth they were entered.
- Monster data: abilities (monsterlily.com) and depth / speed / regen (monster_stats.csv). strategy.txt: medicine on Weak / Rash,
  X = Mimic, a non-unique monster outside its floor range counts as a Mimic threat. The rest is recorded in game_rules.json.
- Heartbeat: every 10 minutes, 3 lines (was one line every 30 s).

# Patch 2026-12-10 (b): bots stuck in the start room

- A game with no floor-1 stairs seen after STAIRS_DEADLINE (4000) steps is truncated and a new one starts.
- Inventory steps cost -0.1 (were -0.01, cheaper than the -0.05 of playing); closed by force after 6 steps (-1), was 40.
- Life Seed and other item glyphs count as items. Map window 27x16 (was 27x12): a seed 7 rows above the player was cut off.
- The observation shape changed: delete or move old models/ before training.

# Patch 2026-12-10 (c): urine altar

- "Pee right here?" was answered No. It is now Yes on an altar that demanded urine (No anywhere else).
- "demands fresh urine" is read as urine (was "fresh"). "pleased with your offering" marks the altar done.
- The yellow drop in the top bar = bladder ready; the ALTAR goal returns to the altar when it shows and urine is wanted.
- Removed the old guess that gave -2 for peeing on an altar. Observation shape is unchanged.
- p is pressed automatically on that altar when the drop shows (the prompt only exists after p).

# v3 2026-12-12: multi-game, cross-platform, three tiers, distributed

- New packages: roguebot/platform (Windows + Linux input, capture, processes, Steam finder + cache, sounds),
  roguebot/games (profiles, terminal + graphical adapters, generic gym env), roguebot/core (facts, three tiers,
  loop guard, encounters, supervisor, extractor), roguebot/training, roguebot/distributed; CLI `python -m roguebot`,
  roguebot.sh / roguebot.cmd. See README_V3.md.
- Monster Lily: movement h j k l / y u b n (was arrows), REST = numpad 5, EXAMINE (x), actions 18 and 19 added
  (old checkpoints do not load). Settings enforced by OCR at any resolution: Boomer, Numpad 5 Rest, Auto Pickup Off,
  Mature Content Original, Icon Graphics Off; SFX / Music never touched (settings_ocr.py replaces the width-based
  settings_reader for enforcement). Victory screen detected from its text. Windows: SendInput, window capture, real
  options file. Screen capture goes through platform.capture and is normalised to 1920x1080.
- Old Dockerfile / compose kept as Dockerfile.legacy / docker-compose.legacy.yml (rebuild_bots.sh points there).
