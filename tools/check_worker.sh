#!/usr/bin/env bash
# Test the committed checkout in an isolated container. No services, ports or writable game/model mounts.
set -euo pipefail
cd "$(dirname "$0")/.."
game=$(realpath "${1:?usage: check_worker.sh GAME_DIR [worker_final.zip]}")
[[ -x "$game/monsterlily" ]] || { echo "Missing executable $game/monsterlily" >&2; exit 1; }
mounts=(-v "$game:/app/game/MonsterLily:ro")
args=()
if [[ -n "${2:-}" ]]; then
    policy=$(realpath "$2")
    [[ -f "$policy" && "$policy" == *.zip ]] || { echo 'Expected a worker .zip' >&2; exit 1; }
    mounts+=(-v "$(dirname "$policy"):/prior:ro")
    args+=(--worker "/prior/$(basename "$policy")")
fi
rev=$(git rev-parse HEAD)
echo "Testing committed source $rev"
image=lilys-triad-worker-smoke:local
git archive "$rev" | docker build -t "$image" -
run=(docker run --rm --network none --shm-size=1g -e ACTOR_SLOTS=1 -e ML_SCREEN_SIZE=640x360
    -e SDL_RENDER_VSYNC=0 -e vblank_mode=0 -e SDL_AUDIODRIVER=dummy -e LOG_IMAGES=0
    -e ML_INPUT=xtest -e ML_NATIVE_CELLS=1 -e OCR_BACKEND=tesserocr)
"${run[@]}" "$image" python -m pytest -q tests/test_worker_training.py tests/test_episode_end.py tests/test_action_audit.py
timeout --kill-after=30s 20m "${run[@]}" -e ML_DRY_NURSE=observe "${mounts[@]}" "$image" \
    python -m tools.worker_smoke "${args[@]}"
