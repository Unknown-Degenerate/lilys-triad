"""Key presses for every kind of game, on Windows and Linux.

One vocabulary of key names is used everywhere in the bot: single characters ("h", ">", "@", "5") and X11 keysym
names ("Return", "Escape", "space", "Up", "KP_5", "greater", "Tab"). A modifier is written "ctrl+x" / "shift+Tab".

    XdotoolKeys   Linux / X11 window of a graphical game (the existing Monster Lily controller, made generic)
    WindowsKeys   Windows window of a graphical game: SendInput with hardware scan codes (SDL, Unity, DirectInput
                  games read scan codes; virtual-key-only injection is ignored by many of them)
    PtyKeys       terminal roguelikes (rogue, nethack, brogue --term, adom): bytes written to the game's pseudo-terminal
    make_keys()   picks the right one
"""
import os
import time

from . import IS_WINDOWS

# keysym names <-> characters
NAMED_CHARS = {"greater": ">", "less": "<", "period": ".", "comma": ",", "question": "?", "slash": "/",
               "colon": ":", "semicolon": ";", "at": "@", "numbersign": "#", "dollar": "$", "exclam": "!",
               "minus": "-", "plus": "+", "equal": "=", "underscore": "_", "asterisk": "*", "percent": "%",
               "ampersand": "&", "apostrophe": "'", "quotedbl": '"', "bracketleft": "[", "bracketright": "]",
               "braceleft": "{", "braceright": "}", "backslash": "\\", "bar": "|", "asciitilde": "~",
               "grave": "`", "parenleft": "(", "parenright": ")", "asciicircum": "^"}
CHAR_NAMES = {v: k for k, v in NAMED_CHARS.items()}


def canonical(key):
    """'greater' -> '>', 'RETURN' -> 'Return', 'enter' -> 'Return', 'esc' -> 'Escape'."""
    low = key.lower()
    alias = {"enter": "Return", "return": "Return", "esc": "Escape", "escape": "Escape", "spc": "space",
             "space": "space", "tab": "Tab", "up": "Up", "down": "Down", "left": "Left", "right": "Right",
             "backspace": "BackSpace", "kp5": "KP_5", "kp_5": "KP_5", "kp_begin": "KP_5"}
    if low in alias:
        return alias[low]
    if key in NAMED_CHARS:
        return NAMED_CHARS[key]
    return key


def split_mods(key):
    parts = key.split("+") if len(key) > 1 and "+" in key[1:] else [key]
    return [p.lower() for p in parts[:-1]], canonical(parts[-1])


class KeySender:
    def bind(self, pid=None, title=None):
        pass

    def press(self, key, hold=0.05):
        raise NotImplementedError

    def press_many(self, keys, gap=0.05):
        ok = True
        for k in keys:
            ok &= bool(self.press(k))
            time.sleep(gap)
        return ok

    def type_text(self, text):
        return self.press_many(list(text), gap=0.02)


# ------------------------------------------------------------------------------------------ Linux / X11
class XdotoolKeys(KeySender):
    """Wraps roguebot.adapters.controller.Controller (window found by pid, then by title)."""

    def __init__(self, title="", display=None):
        from roguebot.adapters.controller import Controller
        self.ctl = Controller(window_name=title or "")
        if display:
            self.ctl.display = display

    def bind(self, pid=None, title=None):
        if title:
            self.ctl.window_name = title
        self.ctl.set_target_pid(pid)

    def press(self, key, hold=0.05):
        mods, k = split_mods(key)
        name = CHAR_NAMES.get(k, k)
        if len(name) == 1 and name.isupper():
            mods, name = mods + ["shift"], name
        sym = "+".join(mods + [name]) if mods else name
        return self.ctl.send_key(sym)


# ------------------------------------------------------------------------------------------ Windows
# set-1 scan codes; True = extended key (E0 prefix)
_SC = {**{c: s for c, s in zip("qwertyuiop", range(0x10, 0x1A))},
       **{c: s for c, s in zip("asdfghjkl", range(0x1E, 0x27))},
       **{c: s for c, s in zip("zxcvbnm", range(0x2C, 0x33))},
       **{c: s for c, s in zip("1234567890", range(0x02, 0x0C))},
       "-": 0x0C, "=": 0x0D, "[": 0x1A, "]": 0x1B, ";": 0x27, "'": 0x28, "`": 0x29, "\\": 0x2B,
       ",": 0x33, ".": 0x34, "/": 0x35, " ": 0x39, "space": 0x39, "Return": 0x1C, "Escape": 0x01,
       "Tab": 0x0F, "BackSpace": 0x0E, "shift": 0x2A, "ctrl": 0x1D, "alt": 0x38,
       "KP_7": 0x47, "KP_8": 0x48, "KP_9": 0x49, "KP_4": 0x4B, "KP_5": 0x4C, "KP_6": 0x4D,
       "KP_1": 0x4F, "KP_2": 0x50, "KP_3": 0x51, "KP_0": 0x52,
       **{f"F{i}": 0x3A + i for i in range(1, 11)}}
_SC_EXT = {"Up": 0x48, "Down": 0x50, "Left": 0x4B, "Right": 0x4D, "Home": 0x47, "End": 0x4F,
           "Prior": 0x49, "Next": 0x51, "Insert": 0x52, "Delete": 0x53}
# US layout: characters typed with shift
_SHIFTED = {"!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
            "_": "-", "+": "=", "{": "[", "}": "]", ":": ";", '"': "'", "~": "`", "|": "\\",
            "<": ",", ">": ".", "?": "/"}


class WindowsKeys(KeySender):
    """SendInput with KEYEVENTF_SCANCODE to the game's foreground window (found by process id, then title)."""

    def __init__(self, title=""):
        import ctypes
        from ctypes import wintypes
        self.ct, self.wt = ctypes, wintypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.title, self.pid, self.hwnd = title, None, None
        try:                                                       # real pixel coordinates on HiDPI screens
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

        ULONG_PTR = ctypes.c_size_t

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

        class _U(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self.KEYBDINPUT, self.INPUT = KEYBDINPUT, INPUT

    def bind(self, pid=None, title=None):
        self.pid, self.hwnd = pid, None
        if title:
            self.title = title

    # window lookup ------------------------------------------------------------------------
    def find_window(self):
        ct, wt, u = self.ct, self.wt, self.user32
        found = []

        @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def cb(hwnd, _):
            if not u.IsWindowVisible(hwnd):
                return True
            pid = wt.DWORD()
            u.GetWindowThreadProcessId(hwnd, ct.byref(pid))
            n = u.GetWindowTextLengthW(hwnd)
            buf = ct.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            r = wt.RECT()
            u.GetWindowRect(hwnd, ct.byref(r))
            area = (r.right - r.left) * (r.bottom - r.top)
            by_pid = self.pid is not None and pid.value == self.pid
            by_title = bool(self.title) and self.title.lower() in buf.value.lower()
            if (by_pid or by_title) and area > 0:
                found.append((by_pid, area, hwnd))
            return True

        u.EnumWindows(cb, 0)
        found.sort(reverse=True)
        self.hwnd = found[0][2] if found else None
        return self.hwnd

    def focus(self):
        if not self.hwnd or not self.user32.IsWindow(self.hwnd):
            self.find_window()
        if not self.hwnd:
            return False
        if self.user32.GetForegroundWindow() != self.hwnd:
            self._raw(0x38, False, True)                  # an ALT tap lets SetForegroundWindow work from a console
            self._raw(0x38, False, False)
            self.user32.ShowWindow(self.hwnd, 9)          # SW_RESTORE
            self.user32.SetForegroundWindow(self.hwnd)
            time.sleep(0.05)
        return True

    def window_rect(self):
        """Client area in screen pixels -> (left, top, width, height) or None."""
        if not self.hwnd and not self.find_window():
            return None
        ct, wt = self.ct, self.wt
        r, pt = wt.RECT(), wt.POINT(0, 0)
        self.user32.GetClientRect(self.hwnd, ct.byref(r))
        self.user32.ClientToScreen(self.hwnd, ct.byref(pt))
        return pt.x, pt.y, r.right - r.left, r.bottom - r.top

    # key injection -------------------------------------------------------------------------
    def _raw(self, scan, ext, down):
        flags = 0x0008 | (0x0001 if ext else 0) | (0 if down else 0x0002)    # SCANCODE | EXTENDED | KEYUP
        inp = self.INPUT(type=1)
        inp.u.ki = self.KEYBDINPUT(0, scan, flags, 0, 0)
        return self.user32.SendInput(1, self.ct.byref(inp), self.ct.sizeof(self.INPUT)) == 1

    def _code(self, k):
        if k in _SC_EXT:
            return _SC_EXT[k], True
        if k in _SC:
            return _SC[k], False
        if len(k) == 1 and k.lower() in _SC:
            return _SC[k.lower()], False
        return None

    def press(self, key, hold=0.05):
        mods, k = split_mods(key)
        if len(k) == 1 and (k.isupper() or k in _SHIFTED):
            mods = mods + ["shift"]
            k = _SHIFTED.get(k, k.lower())
        code = self._code(k)
        if code is None:
            print(f"[WindowsKeys] no scan code for {key!r}")
            return False
        if not self.focus():
            print(f"[WindowsKeys] game window not found (pid={self.pid}, title={self.title!r})")
            return False
        for m in mods:
            self._raw(_SC[m], False, True)
        self._raw(*code, True)
        time.sleep(hold)
        self._raw(*code, False)
        for m in reversed(mods):
            self._raw(_SC[m], False, False)
        return True


# ------------------------------------------------------------------------------------------ terminal games
_PTY_BYTES = {"Return": b"\r", "Escape": b"\x1b", "space": b" ", "Tab": b"\t", "BackSpace": b"\x7f",
              "Up": b"\x1b[A", "Down": b"\x1b[B", "Right": b"\x1b[C", "Left": b"\x1b[D",
              "Home": b"\x1b[H", "End": b"\x1b[F", "KP_5": b"\x1b[E"}


def key_bytes(key):
    mods, k = split_mods(key)
    if k in _PTY_BYTES:
        b = _PTY_BYTES[k]
    elif len(k) == 1:
        b = k.encode("utf-8")
    elif k.startswith("KP_") and k[3:].isdigit():
        b = k[3:].encode()
    else:
        raise KeyError(key)
    if "ctrl" in mods and len(b) == 1:
        b = bytes([b[0] & 0x1F])
    if "alt" in mods or "meta" in mods:
        b = b"\x1b" + b
    return b


class PtyKeys(KeySender):
    """Writes key bytes into a TerminalSession (roguebot.games.terminal)."""

    def __init__(self, session):
        self.session = session

    def press(self, key, hold=0.0):
        try:
            return self.session.write(key_bytes(key))
        except KeyError:
            print(f"[PtyKeys] unknown key {key!r}")
            return False


def make_keys(kind, title="", session=None):
    if kind == "terminal":
        return PtyKeys(session)
    if IS_WINDOWS:
        return WindowsKeys(title)
    return XdotoolKeys(title)


class GameController:
    """Drop-in for the old Linux-only adapters.controller.Controller (send_key / set_target_pid / display),
    backed by xdotool on Linux and SendInput on Windows. Key names are xdotool names or single characters."""

    def __init__(self, window_name="MonsterLily"):
        self.window_name = window_name
        self.display = os.environ.get("DISPLAY", ":0")
        self.target_pid = None
        self._keys = None

    @property
    def keys(self):
        if self._keys is None:
            self._keys = make_keys("graphical", title=self.window_name)
            if isinstance(self._keys, XdotoolKeys):
                self._keys.ctl.display = self.display
            self._keys.bind(self.target_pid, self.window_name)
        return self._keys

    def set_target_pid(self, pid):
        self.target_pid = int(pid) if pid else None
        if self._keys is not None:
            if isinstance(self._keys, XdotoolKeys):
                self._keys.ctl.display = self.display
            self._keys.bind(self.target_pid, self.window_name)

    def send_key(self, key, delay=None):
        if delay is None:
            delay = float(os.environ.get("KEY_DELAY", "0.01"))
        if isinstance(self.keys, XdotoolKeys):
            self.keys.ctl.display = self.display
            return self.keys.ctl.send_key(key, delay=delay)
        ok = self.keys.press(key)
        time.sleep(delay)
        return ok

    def send_text(self, text):
        return self.keys.type_text(text)
