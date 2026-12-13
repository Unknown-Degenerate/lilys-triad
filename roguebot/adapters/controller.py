import os
import subprocess
import time


class Controller:
    """Send input to the game window on this worker's own X display."""

    def __init__(self, target_pid=None, window_name="MonsterLily"):
        self.display = os.environ.get("DISPLAY", ":0")
        self.target_pid = target_pid
        self.window_name = window_name
        self.window_id = None
        # Fast path: cache the window, focus it once, send each key as ONE chained xdotool
        # call (keydown, sleep, keyup) instead of ~5 separate processes. FAST_INPUT=0 disables.
        self.fast = os.environ.get("FAST_INPUT", "1") != "0"
        self._win_checked = 0.0
        self._focused = False

    def set_target_pid(self, pid):
        self.target_pid = int(pid) if pid else None
        self.window_id = None
        self._focused = False
        self._win_checked = 0.0

    def _run(self, args, timeout=3):
        env = os.environ.copy()
        env["DISPLAY"] = self.display
        return subprocess.run(
            args, env=env, check=True, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

    def _find_game_window(self):
        # PID matching avoids accidentally typing into Openbox or another app.
        searches = []
        if self.target_pid:
            searches.append(["xdotool", "search", "--onlyvisible", "--pid", str(self.target_pid)])
        if self.window_name:
            searches.append(["xdotool", "search", "--onlyvisible", "--name", self.window_name])

        for command in searches:
            try:
                result = self._run(command, timeout=2)
                ids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if ids:
                    # Prefer the last matching visible window (usually the game top-level).
                    self.window_id = ids[-1]
                    return self.window_id
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                continue
        self.window_id = None
        return None

    def _send_key_fast(self, key, delay):
        now = time.time()
        if not self.window_id or now - self._win_checked > 5.0:
            self._win_checked = now
            before = self.window_id
            if not self._find_game_window():
                return None                       # let the slow path report the problem
            if self.window_id != before:
                self._focused = False
        cmd = ["xdotool"]
        if not self._focused:
            cmd += ["windowactivate", "--sync", self.window_id, "windowfocus", "--sync", self.window_id]
        cmd += ["keydown", "--clearmodifiers", key, "sleep", "0.06", "keyup", key]
        try:
            self._run(cmd, timeout=4)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            self._focused = False
            self.window_id = None
            return None                           # fall back to the slow, verbose path
        self._focused = True
        time.sleep(delay)
        return True

    def send_key(self, key, delay=None):
        """Activate the Monster Lily window, then send a real key press."""
        if delay is None:
            delay = float(os.environ.get("KEY_DELAY", "0.01"))     # was a fixed 0.05 on top of the key hold
        if self.fast:
            ok = self._send_key_fast(key, delay)
            if ok:
                return True
        window_id = self._find_game_window()
        if not window_id:
            print(
                f"[Controller {self.display}] No visible game window found "
                f"(pid={self.target_pid}, name={self.window_name}); key {key!r} not sent."
            )
            time.sleep(delay)
            return False

        try:
            # SDL games generally consume normal focused X11 key events more
            # reliably than xdotool's --window XSendEvent mode.
            self._run(["xdotool", "windowactivate", "--sync", window_id], timeout=2)
            self._run(["xdotool", "windowfocus", "--sync", window_id], timeout=2)
            self._run(["xdotool", "keydown", "--clearmodifiers", key], timeout=2)
            time.sleep(0.08)
            self._run(["xdotool", "keyup", key], timeout=2)
            time.sleep(delay)
            return True
        except subprocess.TimeoutExpired:
            print(f"[Controller {self.display}] Timeout sending {key!r} to window {window_id}.")
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or str(exc)).strip()
            print(f"[Controller {self.display}] Failed sending {key!r}: {detail}")
        time.sleep(delay)
        return False

    def send_text(self, text):
        window_id = self._find_game_window()
        if not window_id:
            print(f"[Controller {self.display}] No game window; text not sent.")
            return False
        try:
            self._run(["xdotool", "windowactivate", "--sync", window_id], timeout=2)
            self._run(["xdotool", "windowfocus", "--sync", window_id], timeout=2)
            self._run(["xdotool", "type", "--clearmodifiers", "--", text], timeout=3)
            return True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            print(f"[Controller {self.display}] Failed typing text: {exc}")
            return False
