# Voyeur v3

Optional read-only monitoring of existing Monster Lily training processes. This directory is identical in both repositories. The monitoring tools run separately from training. The adapter emits structured event logs when updated code is launched.

## Features

Twitch-inspired selected-worker view and CCTV multi-camera view, light/dark themes, purple-lens CCTV branding, bot-specific Twitch logs, combined CCTV logs, category colors, incidents, and PPO metrics with explanations.

## Automatic startup (testing)

Run `./rebuild_bots.sh worker` (or `manager`, `flat`, `flat-nomem`) as usual. The launcher starts Voyeur after the Docker trainer, using the actual Compose container ID and `ENVS` displays (1–3). The browser URL is printed under Follow logs: Yuri uses http://127.0.0.1:6080 and Triad uses http://127.0.0.1:6081. The host needs Python 3 and Docker access. Set `VOYEUR=0` to skip monitoring or `VOYEUR_PORT=6088` to change its port. An unavailable port or other monitor error does not stop the trainer.

The monitor starts detached, logs diagnostics in `logs/voyeur/`, and serves its own web files from `logs/voyeur/web/`. Routine HTTP access requests are not printed. The monitor exits when its trainer stops; a launcher rebuild stops the old monitor before recreating the trainer. To stop only the dashboard, run `python3 voyeur/launch.py stop` from the checkout. It does not stop Docker. Automatic startup is for the Monster Lily Compose training modes, not build/test/watch/shell/export/probe or Triad's separate movement-only `train` mode. For an existing standalone two-bot deployment use the manual instructions below.

## Existing deployment

From the repository root, run:

    bash voyeur/install.sh /path/to/monster-training/voyeur-frames

This copies only the web assets and backs up the previous index. Existing snapshot, telemetry and HTTP services can continue running. Refresh the browser. Do not start duplicate collectors against the same output directory.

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

Configure three workers with TRIAD_DISPLAYS=99,100,101 or YURI_DISPLAYS=99,100,101. The snapshot collector captures one configured worker every 15 seconds; each worker is revisited every 45 seconds with up to three cameras or every 90 seconds with six cameras. Telemetry reads the retained tail once, then incrementally polls Docker logs every 45 seconds. Last completed PPO metrics and the log cursor persist across collector restarts in .voyeur-state-v4.json. Do not delete that file during a run. The browser refreshes every 15 seconds. Monitoring adds a small amount of host and container load. Stop collectors with Ctrl+C independently of training.

## Limitations

The website supports three cameras per bot; Twitch chat is bot-wide, while CCTV presents all configured cameras. Model-wide PPO statistics are not worker-specific. Deepest confirmed depth can use existing `new floor` logs. The adapter emits `[VOYEUR] event=... worker=... depth=...` for new runs, confirmed descents, confirmed deaths and truncations (plus Triad victories). Inferred terminal screens are counted separately. Mean death depth uses the last confirmed high-water depth; it is not character level. Historical death depths are unavailable before structured logging is deployed. Counts cover observed logs for the current container ID, not an all-time complete database. Incidents reflect only the retained log window. LIVE/CONNECTED denote recent telemetry rather than streaming video or a guarantee of training health. A retained frame can be stale.

Only a reviewed documentation screenshot should be committed; never commit logs, credentials, runtime manifests or model artifacts. The public GitHub repositories receive only source files.

## Review

The website is sourced from the v3 update; the standalone packaging refreshes the worker manifest, allows container configuration, and keeps runtime writes separate. Review on a non-production environment before deployment. Collector regression tests passed; three-worker live smoke tests were reported successful on a local review machine. Delivery-server integration is still unverified.

## Collector verification

    python3 -m unittest discover -s voyeur -p 'test_*.py' -v

The launcher tests use a fake Docker CLI and a local HTTP server; no real training or Docker daemon is needed.

The adapter instrumentation is logging-only and takes effect when the updated bot code is launched. Do not restart an active training run to enable it. Updating only the website and collector is safe to do independently.
