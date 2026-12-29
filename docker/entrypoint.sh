#!/bin/bash
# Starts one Xvfb display (+ openbox) per game slot: :99, :100, ... then runs the command.
SLOTS="${ACTOR_SLOTS:-3}"
if [[ ! -d /tmp/.X11-unix ]]; then mkdir -m 1777 /tmp/.X11-unix; fi
for ((i = 0; i < SLOTS; i++)); do
  d=$((99 + i))
  Xvfb ":$d" -screen 0 "${ML_SCREEN_SIZE:-1920x1080}x24" -nolisten tcp >/dev/null 2>&1 &
done
sleep 2
for ((i = 0; i < SLOTS; i++)); do
  DISPLAY=":$((99 + i))" openbox >/dev/null 2>&1 &
done
export DISPLAY=:99
exec "$@"
