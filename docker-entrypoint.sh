#!/bin/bash
# Start the virtual display (Xvfb) in the background
Xvfb :99 -screen 0 "${ML_SCREEN_SIZE:-1920x1080}x24" &

# Export the display so the game and bot can see it
export DISPLAY=:99

# Execute the command passed to the container (from CMD in Dockerfile)
exec "$@"
