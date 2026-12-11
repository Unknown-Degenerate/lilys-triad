FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV DISPLAY=:99
ENV PYTHONUNBUFFERED=1
ENV OMP_THREAD_LIMIT=1

# Removed steamcmd; added libc6-i386 just in case the game needs 32-bit libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    xvfb x11vnc openbox xauth iproute2 \
    libsdl2-2.0-0 libsdl2-image-2.0-0 libsdl2-ttf-2.0-0 libopenal1 libvorbisfile3 \
    libgl1 libgl1-mesa-dri libglib2.0-0 \
    tesseract-ocr \
    xdotool wmctrl \
    libc6-i386 \
    libx11-6 libxcursor1 libxrandr2 libxi6 libxinerama1 \
    libxfixes3 libxrender1 libxext6 \
    libpulse0 libasound2 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Ensure X11 socket dir exists with proper permissions
RUN mkdir -p /tmp/.X11-unix && chmod 1777 /tmp/.X11-unix

# Launch Xvfb + Openbox on 3 displays
RUN printf '#!/bin/bash\n\
mkdir -p /tmp/.X11-unix\n\
chmod 1777 /tmp/.X11-unix\n\
Xvfb :99 -screen 0 1920x1080x24 &\n\
Xvfb :100 -screen 0 1920x1080x24 &\n\
Xvfb :101 -screen 0 1920x1080x24 &\n\
sleep 3\n\
DISPLAY=:99 openbox &\n\
DISPLAY=:100 openbox &\n\
DISPLAY=:101 openbox &\n\
sleep 2\n\
export DISPLAY=:99\n\
exec "$@"\n' \
    > /usr/local/bin/xvfb-entrypoint && chmod +x /usr/local/bin/xvfb-entrypoint

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m compileall -q /usr/local/lib/python3.10/site-packages >/dev/null 2>&1 || true   # ship bytecode: torch imports are slow without it

COPY . .

ENTRYPOINT ["/usr/local/bin/xvfb-entrypoint"]
CMD ["python", "train.py"]
