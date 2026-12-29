# Voyeur v3

Optional read-only monitoring of existing Monster Lily training processes. This directory is identical in both repositories. The monitoring tools run separately from training. The adapter emits structured event logs when updated code is launched.

## Features

Twitch-inspired selected-worker view and CCTV multi-camera view, light/dark themes, purple-lens CCTV branding, bot-specific Twitch logs, combined CCTV logs, category colors, incidents, and PPO metrics with explanations. The Research menu between Statistics and Config adds run-scoped training history without changing the default Watch view.

## Automatic startup

Run `./rebuild_bots.sh worker` (or `manager`, `flat`, `flat-nomem`) as usual. Either repository starts or reuses the same host-side Voyeur dashboard at http://127.0.0.1:6080 and registers its actual Compose container ID and 1–3 displays. Start the other bot in its own checkout to see both on the same page. Yuri's VNC port is 5900; Triad's is 5901, both bound to localhost. Voyeur itself does not use VNC. `VOYEUR=0` skips registering that trainer; `VOYEUR_PORT` overrides the shared HTTP port (set it before starting the first bot). An unavailable port or monitor error does not stop training.

The shared state and diagnostics live in `~/.local/state/voyeur/` (or `$XDG_STATE_HOME/voyeur/`; override with `VOYEUR_STATE_DIR` for isolated deployments). No routine HTTP access messages are printed. Rebuilding or stopping one bot unregisters only that bot, without changing the other bot's capture clock. The dashboard remains idle if no trainers are registered. `python3 voyeur/launch.py stop` unregisters the current checkout; `python3 voyeur/launch.py stop-all` stops the shared dashboard without stopping any trainer. Automatic startup is for Monster Lily Compose training modes, not build/test/watch/shell/export/probe or Triad's separate movement-only `train` mode.

To attach to two already-running three-worker trainers (no rebuild), from the parent directory containing both checkouts:

    (cd yuri-a-matic && python3 voyeur/launch.py start yuri "$(docker compose ps -q trainer)" 3)
    (cd lilys-triad && python3 voyeur/launch.py start triad "$(docker compose -f docker-compose.legacy.yml ps -q trainer)" 3)

Stop any old manually launched HTTP server and collectors first. The launcher migrates its own previous per-checkout monitor without touching training. Old per-checkout telemetry files stay in place; the new shared collector initially replays all Docker logs still retained for each container.

## Existing deployment

From the repository root, run:

    bash voyeur/install.sh /path/to/monster-training/voyeur-frames

This copies only the web assets and backs up the previous index. Existing snapshot, telemetry and HTTP services can continue running if only the UI changes. To change the capture cadence, stop and restart just the snapshot collector using the new code; no trainer restart is needed. Refresh the browser. Do not start duplicate collectors against the same output directory.

For a running shared monitor, after updating both checkouts, run from either updated checkout:

    python3 voyeur/launch.py reload

This reloads Voyeur only, preserving its port, registrations and local research cache. Neither Docker trainer is restarted. The first backfill can take several minutes; keep the monitor running and check telemetry.log if Docker cannot return its logs.

## New opt-in deployment

Requires a Linux host, Python 3, Docker access and Python/Pillow with X11 capture support in each game container. No noVNC or websockify required. Use an output directory outside the Git checkout.

    OUT="$HOME/monster-training/voyeur-frames"
    bash voyeur/install.sh "$OUT"

In separate terminals, using an account authorized to read Docker logs and execute the screenshot command:

    nice -n 19 bash voyeur/voyeur-snapshot "$OUT"
    nice -n 19 python3 voyeur/collector.py "$OUT"
    python3 -m http.server 6080 --bind 127.0.0.1 --directory "$OUT" > "${OUT}.http.log" 2>&1

HTTP access logs go to a file alongside the output directory rather than the terminal. Open http://localhost:6080. For remote access use an SSH local port forward; never publish the dashboard or Docker socket publicly.

Both collectors accept TRIAD_CONTAINER and YURI_CONTAINER environment variables (defaults monster-triad and monster-yuri); set an unused bot's variable to the empty string. The snapshot collector accepts TRIAD_DISPLAY and YURI_DISPLAY (default 99). For a different Docker Compose deployment, inspect actual container names and displays before starting. Pass the same container settings to both collectors. Use a dedicated output directory per deployment.

Configure three workers with TRIAD_DISPLAYS=99,100,101 or YURI_DISPLAYS=99,100,101. Each bot has its own independent monotonic capture clock: one worker is captured every 45 seconds; with two or three workers, that bot captures the next worker every 15 seconds (30 or 45 seconds per camera, respectively). Adding another bot does not delay or reset the first bot's timer. Telemetry reads all retained timestamped Docker logs once for each container, then polls incrementally every 45 seconds using the last timestamp and boundary row count. Completed PPO tables (valid total_timesteps and n_updates), including episode reward, episode length and FPS, and structured/legacy gameplay markers are stored in .voyeur-state-v5.json. The old .voyeur-state-v4.json is left untouched. Do not delete the v5 cache during a run. A failed initial Docker log read is retried without advancing the cursor. The browser refreshes every 15 seconds. Monitoring adds a small amount of host and container load. Stop collectors with Ctrl+C independently of training.

## Research dashboard

Research fetches research.json only when opened. Select a retained run for each bot, hide either bot, compare samples by total timesteps or wall-clock time, or export selected PPO tables as CSV. Each graph shows its latest available value and valid sample count; missing metrics are gaps, not zeros. The six graphs cover episode reward, episode length, explained variance, policy entropy, FPS and approximate KL. The outcome table distinguishes structured events from legacy floor markers, inferred terminal screens and stair-search timeouts; these sources can overlap and must not be added.

The first import spools the available Docker log output to a temporary file rather than reading the entire log into RAM. The private v5 cache is written atomically after each polling cycle and preserves earlier container sessions. Each history segment records observed timestamps; container changes, known container start boundaries and decreasing timestep counters separate segments. These are observed log segments, not verified model/checkpoint identities. Reconnecting to a cached container resumes its cursor. Docker rotation or deleted containers can make older history unavailable; v4 only held the latest metrics, not a recoverable time series. Keep cache files out of Git and retain backups if long-term history is important.

## Limitations

The website supports three cameras per bot; Twitch chat is bot-wide, while CCTV presents all configured cameras. Model-wide PPO statistics are not worker-specific. Deepest confirmed depth can use existing `new floor` logs. The adapter emits `[VOYEUR] event=... worker=... depth=...` for new runs, confirmed descents, confirmed deaths and truncations (plus Triad victories). Inferred terminal screens are counted separately. Mean death depth uses the last confirmed high-water depth; it is not character level. Historical death depths are unavailable before structured logging is deployed. Counts cover observed logs for the current container ID, not an all-time complete database. Incidents reflect only the retained log window. LIVE/CONNECTED denote recent telemetry rather than streaming video or a guarantee of training health. A retained frame can be stale.

Only a reviewed documentation screenshot should be committed; never commit logs, credentials, runtime manifests or model artifacts. The public GitHub repositories receive only source files.

## Review

The website is sourced from the v3 update; the standalone packaging refreshes the worker manifest, allows container configuration, and keeps runtime writes separate. Review on a non-production environment before deployment. Collector regression tests passed; three-worker live smoke tests were reported successful on a local review machine. Delivery-server integration is still unverified.

## Collector verification

    python3 -m unittest discover -s voyeur -p 'test_*.py' -v

The launcher tests use a fake Docker CLI, a local HTTP server and two checkout directories. Scheduler tests verify the 45-second and 15-second modes, independent timer phases, and a slow or replaced bot not delaying the other. No real training or Docker daemon is needed.

The adapter instrumentation is logging-only and takes effect when the updated bot code is launched. Do not restart an active training run to enable it. Updating only the website and collector is safe to do independently.
