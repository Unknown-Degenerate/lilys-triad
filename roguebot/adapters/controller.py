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
        # Prefer a persistent XTEST connection. Retain the chained xdotool fallback.
        self._x = self._window = self._connection = None
        self._warned = False
        self.xtest_count = 0
        self._hold = float(os.getenv("ML_KEY_HOLD_MS", "60")) / 1000
        if not 0.001 <= self._hold <= 1:
            raise ValueError("ML_KEY_HOLD_MS must be between 1 and 1000")
        self.fast = os.environ.get("FAST_INPUT", "1") != "0"
        self._win_checked = 0.0
        self._focused = False

    def set_target_pid(self, pid):
        self._close_x()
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
        if self.window_name and (not self.target_pid or self.window_name != "MonsterLily"):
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

    def _close_x(self):
        if self._x is not None:
            try:
                self._x.close()
            except Exception:
                pass
        self._x = self._window = None
        self._connection = None

    def _send_xtest(self, key, delay):
        """Return None only before any XTEST event, when the backend is unavailable."""
        if not self.target_pid:
            return None
        owner = (os.getpid(), self.display, self.target_pid)
        sent = []
        attempted = False
        try:
            from Xlib import X, XK, Xatom, display
            from Xlib.ext import xtest
            if self._connection != owner:
                self._close_x()
                self._x = display.Display(self.display)
                if not self._x.has_extension("XTEST"):
                    self._close_x()
                    return None
                self._connection = owner
                self._pid_atom = self._x.intern_atom("_NET_WM_PID")
                self._clients = self._x.intern_atom("_NET_CLIENT_LIST")
            client = self._x

            def matches(w):
                prop = w.get_full_property(self._pid_atom, Xatom.CARDINAL)
                return (prop is not None and len(prop.value) > 0
                        and int(prop.value[0]) == self.target_pid
                        and w.get_attributes().map_state == X.IsViewable)

            if self._window is None or not matches(self._window):
                self._window = None
                root = client.screen().root
                prop = root.get_full_property(self._clients, Xatom.WINDOW)
                candidates = ([client.create_resource_object("window", int(i)) for i in prop.value]
                              if prop else root.query_tree().children)
                self._window = next((w for w in reversed(candidates) if matches(w)), None)
            if self._window is None:
                return False
            parts = key.split("+") if len(key) > 1 else [key]
            name = parts[-1]
            symbol = ord(name) if len(name) == 1 else XK.string_to_keysym(name)
            options = [(i, code) for code, i in client.keysym_to_keycodes(symbol)
                       if i in (0, 1)] if symbol else []
            if not options:
                return None
            level, code = min(options)
            aliases = {"ctrl": "Control_L", "shift": "Shift_L", "alt": "Alt_L"}
            mods = [aliases.get(v.lower(), v) for v in parts[:-1]]
            if level and "Shift_L" not in mods:
                mods.append("Shift_L")
            codes = [client.keysym_to_keycode(XK.string_to_keysym(v)) for v in mods] + [code]
            if not all(codes):
                return None
            if client.get_input_focus().focus != self._window:
                self._window.set_input_focus(X.RevertToParent, X.CurrentTime)
                if client.get_input_focus().focus != self._window:
                    return False
            try:
                for k in codes:
                    attempted = True
                    xtest.fake_input(client, X.KeyPress, k)
                    sent.append(k)
                client.flush()
                time.sleep(self._hold)
            finally:
                for k in reversed(sent):
                    xtest.fake_input(client, X.KeyRelease, k)
                client.sync()
            self.xtest_count += 1
            time.sleep(delay)
            return True
        except (ImportError, OSError) as exc:
            self._close_x()
            if not self._warned:
                print(f"[Controller {self.display}] XTEST unavailable ({exc})", flush=True)
                self._warned = True
            return False if attempted else None
        except Exception as exc:
            # A destroyed window or a dropped connection must never cause key replay.
            self._close_x()
            if not self._warned:
                print(f"[Controller {self.display}] XTEST stopped ({exc})", flush=True)
                self._warned = True
            return False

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
        if self.fast and self.window_name == "MonsterLily" and os.getenv("ML_INPUT", "xtest") == "xtest":
            ok = self._send_xtest(key, delay)
            if ok is not None:
                return ok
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
