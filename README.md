# Lily’s Triad

**Experimental build.** Lily’s Triad learns by playing with itself as three different people. The strategist chooses a goal, the tactician picks a way to reach it, and the executor presses the keys. They share one character and one death screen.

The current experiment trains the executor on eight directions and wait. Its nine-action policy cannot explicitly descend or manage equipment. Keep it separate from the full-action trainer.

## Run a movement test

On Linux x86-64 with Docker, build once from this checkout. The launcher runs one worker with a temporary writable game copy. Supply your own installations. The default step count is zero, which tests directional movement only.

```bash
docker build -t triad-testing:local .
./docker/motion.sh brogue
./docker/motion.sh nethack
./docker/motion.sh rogue 0 /path/to/rogue-directory
./docker/motion.sh monsterlily 0 "/path/to/Monster Lily"
./docker/motion.sh adom 0 /path/to/ADOM
./docker/motion.sh cavesofqud 0 "/path/to/Caves of Qud"
./docker/motion.sh rogueelements 0 /path/to/PMDO
docker build --build-arg WITH_WINE=1 -t triad-testing:wine .
TRIAD_IMAGE=triad-testing:wine ./docker/motion.sh cogmind 0 /path/to/Cogmind
```

## Continue training

```bash
RESUME_FROM="$HOME/Downloads/triad-check/ppo" ./docker/motion.sh brogue 512
./docker/motion.sh nethack 512
./docker/motion.sh rogue 512 /path/to/rogue-directory
```

Use a multiple of 256 additional steps. The first Brogue import reads your trusted local `motion9.zip` and `motion9-normalize.pkl` through a read-only mount. Omit RESUME_FROM for a new run. A saved checkpoint takes precedence. Use a distinct VARIANT value for a mod or a different game build.

Each completed rollout stores policy, normalization and movement statistics together under `shared/models/motion9/<game>/<variant>/step-*`. Check disk space for long runs. Resume restores weights, optimizer and normalization and starts a new episode. The movement probe is excluded from training counts. The worker stops after 64 consecutive unconfirmed actions. A centred camera uses map scrolling to infer movement, so check the results against screenshots.

## Evidence and limits

| Game | Current evidence |
|---|---|
| Brogue CE | User verified 512 live steps on stable. Testing imported a simulated checkpoint of the same format. |
| NetHack 3.6.7 | Native Linux, real game. Saved at step 256 and resumed to 512. |
| Rogue | Native Linux, real game. Saved at step 256 and resumed to 512, including a death and restart. |
| Monster Lily | Dedicated screen reader and action indices. New movement mode needs live validation. |
| ADOM | Steam edition needs a running Steam client. The isolated image cannot start that client. Try a compatible standalone build. |
| Caves of Qud | Experimental graphical reader. Use classic ASCII display. |
| Cogmind | Experimental Wine route. Use ASCII mode. |
| Rogue Elements | Experimental PMDO or Linux x86_64 executable profile. Key bindings vary by game. |

Native Linux equivalent with dependencies installed is `./roguebot.sh motion --game nethack --steps 512`. Native launches use the installed game and its save environment. Use disposable saves. Native models go under `models/motion9`. The launcher accepts custom JSON profiles via the native CLI. Automated checks run with `python -m pytest -q`. Docker builds and the remaining graphical games need local verification.

## Choose a game and duration

Run `./rebuild_bots.sh` and choose **11**, or run `./rebuild_bots.sh train`. Choose one of the eight game profiles, a duration type, and optionally a game directory. The first ten commands retain their original behavior.

```bash
./rebuild_bots.sh train brogue 8192
./rebuild_bots.sh train nethack 2^13
./rebuild_bots.sh train brogue 0.5h
./rebuild_bots.sh train rogue 2h "/path/to/rogue"
```

The new option builds a separate image and runs one nine-action movement worker in the foreground. It resumes the latest testing-format checkpoint for the game and variant in `shared/models/motion9`. Supply `RESUME_FROM="$HOME/Downloads/triad-check/ppo"` for the first import of a trusted Brogue diagnostic. Both branches share this storage when run from the same checkout. Set `VARIANT` to isolate experiments.

Steps are additional powers of two starting at 256. Decimal hours use elapsed training time, excluding the build, initial movement check and model loading. When the timer expires, the worker finishes and saves the active 256-step rollout. Very short runs still complete one rollout. Longer runs retain a checkpoint per rollout. The menu lists profiles even when game files, Steam or Wine prerequisites are missing. Cogmind selects the Wine build. Steam ADOM still requires a suitable runtime.

## Watch a training run

Voyeur is a read-only browser interface for observing Monster Lily workers. Use the CCTV view to inspect several games at once or switch to the individual worker view. The cameras represent separate game instances, not the strategist, tactician and executor.

The interface records confirmed dungeon progression, deaths, incidents and PPO statistics. It runs separately from the trainer and can be stopped without ending an experiment. Inspect the screenshots alongside the statistics; a high explained variance alone proves very little. See [setup instructions](voyeur/README.md).

[![Voyeur dark CCTV overview with three workers from each bot](voyeur/screenshot.webp)](https://raw.githubusercontent.com/Unknown-Degenerate/lilys-triad/stable/voyeur/screenshot.webp)

## Episode evaluation

Play and training workers append one JSON object per completed episode to `evaluation.jsonl` in the game/variant data directory. Records include stairs found, floor completions, deepest floor, boss reach, looting, equipment upgrades, and failure reasons such as `unprepared_descent` and `pathological_loop`.

The endless play command also writes aggregate rates to `play_stats.json` under the `evaluation` key. Its first boss floor defaults to 8 and can be changed with `python -m roguebot play --game monsterlily --boss-floor 8`. Use `boss_reached_rate` for the 90% first-boss target and `floor_completion_rate` for the 80% next-floor target. Equipment is reported as `null` when a game does not expose gear scores, so an unknown equipment state is not treated as proof of an unprepared death.

Recent-window floor/boss/prepared-descent rates and a decay flag compare the last two bounded episode windows. Strategy and tactic summaries report floor-completion and boss-reach rates. Voyeur's `stats.json` also includes Docker CPU/memory statistics when available and derives `steps_per_second` and `ms_per_step` from PPO telemetry.

The Compose trainer mounts `MONSTER_LILY_GAME_DIR` (default `/home/unk/Documents/MonsterLily-Primary`) read-only and keeps evaluation/encounter data in the ignored `ROGUEBOT_DATA` volume (default `/app/data`). `TRAINER_CPUS`, `TRAINER_MEMORY`, and `TRAINER_PIDS` bound container resources (defaults `6`, `6g`, and `512`).
