#!/bin/bash
# Start the virtual display (Xvfb) in the background
Xvfb :99 -screen 0 1920x1080x24 &

# Export the display so the game and bot can see it
export DISPLAY=:99

# Execute the command passed to the container (from CMD in Dockerfile)
exec "$@"
