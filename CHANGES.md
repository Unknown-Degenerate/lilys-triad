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
