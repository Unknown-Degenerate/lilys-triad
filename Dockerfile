# One image for every role: coordinator, actor (games on virtual displays), learner.
FROM python:3.11-slim-bookworm

ARG WITH_WINE=0
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 OMP_THREAD_LIMIT=1 \
    ROGUEBOT_DOCKER=1 ROGUEBOT_DATA=/shared/data ROGUEBOT_MODELS=/shared/models ROGUEBOT_CACHE=/shared/cache

RUN dpkg --add-architecture i386 && apt-get update && apt-get install -y --no-install-recommends \
        xvfb x11vnc openbox xauth xdotool wmctrl \
        libsdl2-2.0-0 libsdl2-image-2.0-0 libsdl2-ttf-2.0-0 libopenal1 libvorbisfile3 \
        libgl1 libgl1-mesa-dri libglib2.0-0 libx11-6 libxcursor1 libxrandr2 libxi6 libxinerama1 \
        libxfixes3 libxrender1 libxext6 libpulse0 libasound2 \
        tesseract-ocr nethack-console libsdl2-mixer-2.0-0 libsdl2-net-2.0-0 libncursesw6 \
        libc6:i386 libstdc++6:i386 libgl1:i386 libgl1-mesa-dri:i386 libopenal1:i386 \
        libsdl2-2.0-0:i386 libsdl2-image-2.0-0:i386 libsdl2-mixer-2.0-0:i386 \
        libsdl2-net-2.0-0:i386 libsdl2-ttf-2.0-0:i386 libncurses5:i386 libtinfo5:i386 libcurl3-gnutls:i386 \
    && if [ "$WITH_WINE" = 1 ]; then apt-get install -y --no-install-recommends wine wine64 wine32:i386; fi \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/.X11-unix && chmod 1777 /tmp/.X11-unix

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && (python -m compileall -q /usr/local/lib/python3.11/site-packages >/dev/null 2>&1 || true)
COPY . .
RUN chmod +x docker/entrypoint.sh roguebot.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["python", "-m", "roguebot", "actor"]
