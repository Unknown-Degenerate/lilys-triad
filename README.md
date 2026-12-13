# Lily’s Triad

> **Not a working release.** This is an experimental build. ADOM and Brogue CE still need live gameplay verification. A saved model alone proves very little.

Lily’s Triad is a bot learning to play roguelikes by playing with itself as three different people. They share one character, one keyboard and, inevitably, one death screen.

| Who | Question | Example |
|---|---|---|
| Strategist | What should we accomplish? | “Get to the next floor.” |
| Tactician | How do we get there? | “Go around the enemy.” |
| Executor | Which key do I press now? | “One step west.” |

The three roles cooperate on a single run. Training starts with the executor. The tactician then learns to direct it, and the strategist learns to choose longer-term goals. The project uses hierarchical reinforcement learning. There are no opposing copies of the bot in the dungeon.

## 1. Check a game first

On Linux x86-64 with Docker Compose, run these commands from the repository root. Supply your own game files.

```bash
docker compose build actor
./docker/triad.sh brogue verify "$HOME/Downloads/roguebot_v3/game/BrogueCE-linux"
./docker/triad.sh adom verify "$HOME/.steam/steam/steamapps/common/ADOM"
```

The launcher mounts the installation read-only and runs a temporary writable copy. Brogue CE starts in graphical mode with a new game. The Docker image includes 32-bit libraries for Steam ADOM. Steam integration, character creation and graphical player detection may still fail.

If ADOM cannot resolve `libsteam_api.so`, verify the installation in Steam. The launcher searches the game directory for a 32-bit x86 copy. Set `ADOM_STEAM_API` to the absolute path of the library supplied with ADOM if it lives elsewhere.

Verification looks for a player, sends one wait command and checks the next screen. Brogue also requires a one-cell displacement matching a movement key in a disposable run. Its reader matches the sidebar icon against the dungeon area of the SDL window. Inspect the current run’s screenshots in `shared/data/verify/<game>/`. A menu can fool the image classifier. An unchanged screen leaves turn advancement unconfirmed. Stop if you cannot verify gameplay.

## 2. Try one short training run

After checking the screenshots, run one worker with a small executor budget.

```bash
STEPS=5000 TIER=executor ./docker/triad.sh brogue train "$HOME/Downloads/roguebot_v3/game/BrogueCE-linux"
```

Replace `brogue` and the path for ADOM. The launcher repeats verification before training. Models live under `shared/models/<game>/<variant>/`. Back up earlier experiments before resuming. Earlier builds could record a failed launch as a death and save a model without gameplay.

## 3. Development

The Python package is `roguebot`. Use `./roguebot.sh --help` for the native CLI. The root `rebuild_bots.sh` runs the legacy Monster Lily project. Use `docker/triad.sh` for the checks above.

```bash
docker compose run --rm --no-deps -e ACTOR_SLOTS=0 actor python -m pytest -q
```

The offline suite uses simulated games and controlled failures. Live dungeon progression remains unverified.
