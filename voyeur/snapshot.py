#!/usr/bin/env python3
"""Read-only snapshots, with independent monotonic round-robin clocks per bot."""
import concurrent.futures
from pathlib import Path
import subprocess
import sys
import time
from bot_config import read_bots, write_json

CAPTURE = """
from PIL import ImageGrab
import sys
im = ImageGrab.grab()
im.thumbnail((960, 540))
im.convert("RGB").save(sys.stdout.buffer, format="JPEG", quality=75)
"""


def interval(displays):
    return 45 if len(displays) == 1 else 15


class Schedule:
    def __init__(self):
        self.bots = {}
        self.next = {}
        self.index = {}

    def configure(self, bots, now):
        changed = {b for b in self.bots.keys() | bots.keys()
                   if self.bots.get(b) != bots.get(b)}
        for bot in changed:
            self.next.pop(bot, None)
            self.index.pop(bot, None)
            if bot in bots:
                self.next[bot] = now
                self.index[bot] = 0
        self.bots = dict(bots)
        return changed

    def due(self, now, busy=()):
        for bot, config in self.bots.items():
            if bot in busy or now < self.next[bot]:
                continue
            container, displays = config
            i = self.index[bot]
            self.index[bot] = (i + 1) % len(displays)
            self.next[bot] = now + interval(displays)
            yield bot, config, displays[i]


def capture(container, display):
    result = subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:" + display, container,
         "python3", "-c", CAPTURE], capture_output=True, timeout=10, check=True)
    if not result.stdout.startswith(b"\xff\xd8"):
        raise RuntimeError("Screenshot is not a JPEG")
    return result.stdout


def manifest(out, bots):
    workers = []
    for bot, (_, displays) in bots.items():
        for display in displays:
            name = f"monster-{bot}-{display}.jpg"
            path = out / name
            workers.append(dict(file=name, captured_at=path.stat().st_mtime if path.exists() else None,
                                interval=interval(displays) * len(displays)))
    write_json(out / "workers.json", workers)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    schedule = Schedule()
    jobs = {}
    initial = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            now = time.monotonic()
            changed = schedule.configure(read_bots(), now)
            for bot in changed:
                for path in out.glob(f"monster-{bot}-*.jpg"):
                    path.unlink(missing_ok=True)
            for bot, (config, display, future) in list(jobs.items()):
                if not future.done():
                    continue
                del jobs[bot]
                if schedule.bots.get(bot) != config:
                    continue  # Discard a capture from an old container/registration.
                try:
                    body = future.result()
                    path = out / f"monster-{bot}-{display}.jpg"
                    tmp = path.with_suffix(".jpg.tmp")
                    tmp.write_bytes(body)
                    tmp.replace(path)
                    changed.add(bot)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    print(f"{bot} :{display}: {exc}", file=sys.stderr, flush=True)
            if initial or changed:
                manifest(out, schedule.bots)
                initial = False
            for bot, config, display in schedule.due(now, jobs):
                jobs[bot] = (config, display, pool.submit(capture, config[0], display))
            time.sleep(0.25)


if __name__ == "__main__":
    main()
