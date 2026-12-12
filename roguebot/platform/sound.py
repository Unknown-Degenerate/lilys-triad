"""Reaction sounds. The user gives a folder (--sounds DIR); without one, nothing here ever runs.

A file is picked for an event by its name: victory.wav, victory_2.ogg, Victory-chime.mp3 ... all answer "victory".
Events used by the bot: victory, death, levelup, descend, start, retrain, stuck. A missing event is simply silent.
Playback never blocks the bot (except block=True) and never raises.

Windows: winsound for .wav, otherwise ffplay or PowerShell's MediaPlayer. Linux: paplay, pw-play, aplay (wav), ffplay, mpv.
"""
import os
import random
import shutil
import subprocess

from . import IS_WINDOWS

EXTS = (".wav", ".ogg", ".mp3", ".flac", ".oga", ".opus")
EVENTS = ("victory", "death", "levelup", "descend", "start", "retrain", "stuck")


class SoundBoard:
    def __init__(self, folder=None, log=print):
        self.log = log
        self.folder = folder if folder and os.path.isdir(folder) else None
        if folder and not self.folder:
            log(f"[Sound] folder not found: {folder!r}; reaction sounds are off")
        self.files = {}
        if self.folder:
            for name in sorted(os.listdir(self.folder)):
                stem, ext = os.path.splitext(name)
                if ext.lower() not in EXTS:
                    continue
                low = stem.lower()
                for ev in EVENTS:
                    if low.startswith(ev):
                        self.files.setdefault(ev, []).append(os.path.join(self.folder, name))
            log(f"[Sound] {self.folder}: " + (", ".join(f"{k} x{len(v)}" for k, v in self.files.items()) or "no usable files"))
        self._warned = False

    @property
    def enabled(self):
        return self.folder is not None

    def has(self, event):
        return bool(self.files.get(event))

    def play(self, event, block=False):
        """Play a random file for this event. Returns True when a player was started."""
        if not self.enabled or not self.files.get(event):
            return False
        path = random.choice(self.files[event])
        try:
            return self._play(path, block)
        except Exception as exc:                       # sound must never take the bot down
            if not self._warned:
                self._warned = True
                self.log(f"[Sound] cannot play {path}: {exc}")
            return False

    def _play(self, path, block):
        ext = os.path.splitext(path)[1].lower()
        if IS_WINDOWS and ext == ".wav":
            import winsound
            flags = winsound.SND_FILENAME | (0 if block else winsound.SND_ASYNC)
            winsound.PlaySound(path, flags)
            return True
        cmd = self._command(path, ext)
        if not cmd:
            if not self._warned:
                self._warned = True
                self.log("[Sound] no audio player found (install ffmpeg/ffplay, pulseaudio-utils or alsa-utils)")
            return False
        kw = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        if IS_WINDOWS:
            kw["creationflags"] = 0x08000000                     # CREATE_NO_WINDOW
        p = subprocess.Popen(cmd, **kw)
        if block:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        return True

    @staticmethod
    def _command(path, ext):
        if shutil.which("ffplay"):
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
        if IS_WINDOWS:
            ps = ("Add-Type -AssemblyName PresentationCore; $p = New-Object System.Windows.Media.MediaPlayer; "
                  f"$p.Open([uri]'{os.path.abspath(path)}'); $p.Play(); Start-Sleep -s 1; "
                  "while ($p.Position -lt $p.NaturalDuration.TimeSpan) { Start-Sleep -m 200 }")
            return ["powershell", "-NoProfile", "-Command", ps]
        for player in ("paplay", "pw-play"):
            if shutil.which(player):
                return [player, path]
        if ext == ".wav" and shutil.which("aplay"):
            return ["aplay", "-q", path]
        if shutil.which("mpv"):
            return ["mpv", "--no-video", "--really-quiet", path]
        return None
