"""Run a console roguelike inside a pseudo-terminal and keep an emulated screen of it.

Linux: pty + subprocess. Windows: pywinpty (pip install pywinpty). The screen is emulated by `pyte` when installed,
otherwise by MiniVT below, a small VT100/xterm subset that covers what curses games emit (cursor addressing,
erase, scroll regions, insert/delete, DEC line drawing, attributes ignored).
"""
import os
import re
import threading
import time

from roguebot.platform import IS_WINDOWS

# DEC special graphics (ESC ( 0) -> plain ASCII the parser understands
_DEC = {"j": "+", "k": "+", "l": "+", "m": "+", "n": "+", "q": "-", "x": "|", "t": "+", "u": "+", "v": "+",
        "w": "+", "a": "#", "`": "*", "~": ".", "f": "'", "g": "#", "o": "-", "s": "_", "0": "#", "y": "<", "z": ">"}


class MiniVT:
    """Tiny terminal emulator: .display -> list of rows (str), .cursor -> (x, y)."""

    def __init__(self, cols=80, rows=24):
        self.cols, self.rows = cols, rows
        self.buf = [[" "] * cols for _ in range(rows)]
        self.x = self.y = 0
        self.saved = (0, 0)
        self.top, self.bottom = 0, rows - 1
        self.g0_dec = False
        self._pending = ""

    # ---------------------------------------------------------------- helpers
    def _clip(self):
        self.x = max(0, min(self.cols - 1, self.x))
        self.y = max(0, min(self.rows - 1, self.y))

    def _scroll_up(self, n=1):
        for _ in range(n):
            del self.buf[self.top]
            self.buf.insert(self.bottom, [" "] * self.cols)

    def _scroll_down(self, n=1):
        for _ in range(n):
            del self.buf[self.bottom]
            self.buf.insert(self.top, [" "] * self.cols)

    def _newline(self):
        if self.y == self.bottom:
            self._scroll_up()
        elif self.y < self.rows - 1:
            self.y += 1

    def _put(self, ch):
        if self.x >= self.cols:
            self.x = 0
            self._newline()
        if self.g0_dec:
            ch = _DEC.get(ch, ch)
        self.buf[self.y][self.x] = ch
        self.x += 1

    # ---------------------------------------------------------------- CSI
    def _csi(self, params, final, private):
        nums = [int(p) if p.isdigit() else 0 for p in params.split(";")] if params else []

        def n(i=0, d=1):
            return nums[i] if len(nums) > i and nums[i] else d

        if private:                       # ?25l, ?1049h ... modes: nothing to draw
            if final in "hl" and params in ("1049", "47", "1047"):
                self.buf = [[" "] * self.cols for _ in range(self.rows)]
            return
        if final in "Hf":
            self.y, self.x = n(0) - 1, n(1) - 1
        elif final == "A":
            self.y -= n()
        elif final == "B":
            self.y += n()
        elif final == "C":
            self.x += n()
        elif final == "D":
            self.x -= n()
        elif final == "E":
            self.y, self.x = self.y + n(), 0
        elif final == "F":
            self.y, self.x = self.y - n(), 0
        elif final == "G" or final == "`":
            self.x = n() - 1
        elif final == "d":
            self.y = n() - 1
        elif final == "J":
            mode = nums[0] if nums else 0
            if mode == 0:
                self.buf[self.y][self.x:] = [" "] * (self.cols - self.x)
                for r in range(self.y + 1, self.rows):
                    self.buf[r] = [" "] * self.cols
            elif mode == 1:
                for r in range(self.y):
                    self.buf[r] = [" "] * self.cols
                self.buf[self.y][:self.x + 1] = [" "] * (self.x + 1)
            else:
                self.buf = [[" "] * self.cols for _ in range(self.rows)]
        elif final == "K":
            mode = nums[0] if nums else 0
            row = self.buf[self.y]
            if mode == 0:
                row[self.x:] = [" "] * (self.cols - self.x)
            elif mode == 1:
                row[:self.x + 1] = [" "] * (self.x + 1)
            else:
                self.buf[self.y] = [" "] * self.cols
        elif final == "X":
            k = n()
            self.buf[self.y][self.x:self.x + k] = [" "] * min(k, self.cols - self.x)
        elif final == "P":
            row = self.buf[self.y]
            k = min(n(), self.cols - self.x)
            del row[self.x:self.x + k]
            row.extend([" "] * k)
        elif final == "@":
            row = self.buf[self.y]
            k = min(n(), self.cols - self.x)
            for _ in range(k):
                row.insert(self.x, " ")
            del row[self.cols:]
        elif final == "L":
            for _ in range(n()):
                if self.top <= self.y <= self.bottom:
                    del self.buf[self.bottom]
                    self.buf.insert(self.y, [" "] * self.cols)
        elif final == "M":
            for _ in range(n()):
                if self.top <= self.y <= self.bottom:
                    del self.buf[self.y]
                    self.buf.insert(self.bottom, [" "] * self.cols)
        elif final == "S":
            self._scroll_up(n())
        elif final == "T":
            self._scroll_down(n())
        elif final == "r":
            self.top = (nums[0] if nums and nums[0] else 1) - 1
            self.bottom = (nums[1] if len(nums) > 1 and nums[1] else self.rows) - 1
            self.x = self.y = 0
        elif final == "s":
            self.saved = (self.x, self.y)
        elif final == "u":
            self.x, self.y = self.saved
        self._clip()

    # ---------------------------------------------------------------- input
    _SEQ = re.compile(r"\x1b\[([?>=]?)([0-9;]*)([@-~])|\x1b\]([^\x07\x1b]*)(\x07|\x1b\\)|\x1b([()][0-9A-Za-z])|\x1b([78DEMc=>])")

    def feed(self, text):
        text = self._pending + text
        self._pending = ""
        i, L = 0, len(text)
        while i < L:
            ch = text[i]
            if ch == "\x1b":
                m = self._SEQ.match(text, i)
                if not m:
                    if L - i < 32:               # incomplete escape sequence: wait for more bytes
                        self._pending = text[i:]
                        return
                    i += 1
                    continue
                if m.group(3) is not None:
                    self._csi(m.group(2), m.group(3), m.group(1) in ("?", ">", "="))
                elif m.group(6):
                    if m.group(6)[0] == "(":
                        self.g0_dec = m.group(6)[1] == "0"
                elif m.group(7):
                    c = m.group(7)
                    if c == "7":
                        self.saved = (self.x, self.y)
                    elif c == "8":
                        self.x, self.y = self.saved
                    elif c == "D":
                        self._newline()
                    elif c == "E":
                        self.x = 0
                        self._newline()
                    elif c == "M":
                        if self.y == self.top:
                            self._scroll_down()
                        else:
                            self.y -= 1
                    elif c == "c":
                        self.__init__(self.cols, self.rows)
                i = m.end()
                continue
            if ch == "\r":
                self.x = 0
            elif ch == "\n" or ch == "\x0b" or ch == "\x0c":
                self._newline()
            elif ch == "\b":
                self.x = max(0, self.x - 1)
            elif ch == "\t":
                self.x = min(self.cols - 1, (self.x // 8 + 1) * 8)
            elif ch == "\x0e":
                self.g0_dec = True
            elif ch == "\x0f":
                self.g0_dec = False
            elif ch >= " " and ch != "\x7f":
                self._put(ch)
            i += 1

    @property
    def display(self):
        return ["".join(r) for r in self.buf]

    @property
    def cursor(self):
        return self.x, self.y


class _PyteScreen:
    """pyte, when installed: same interface as MiniVT."""

    def __init__(self, cols, rows):
        import pyte
        self.screen = pyte.Screen(cols, rows)
        self.stream = pyte.Stream(self.screen)

    def feed(self, text):
        self.stream.feed(text)

    @property
    def display(self):
        return list(self.screen.display)

    @property
    def cursor(self):
        return self.screen.cursor.x, self.screen.cursor.y


def make_screen(cols, rows):
    if os.environ.get("ROGUEBOT_VT", "") != "mini":
        try:
            return _PyteScreen(cols, rows)
        except ImportError:
            pass
    return MiniVT(cols, rows)


class TerminalSession:
    """A game process attached to a pseudo-terminal; a reader thread feeds the emulated screen."""

    def __init__(self, cmd, cwd=None, env=None, cols=80, rows=24, log=print):
        self.cmd, self.cwd, self.cols, self.rows, self.log = list(cmd), cwd, cols, rows, log
        self.env = dict(os.environ if env is None else env)
        self.env.setdefault("TERM", "xterm")
        self.env["COLUMNS"], self.env["LINES"] = str(cols), str(rows)
        self.screen = make_screen(cols, rows)
        self.lock = threading.Lock()
        self.proc = None
        self._fd = None
        self._winpty = None
        self.last_output = 0.0
        self.bytes_in = 0
        self._stop = threading.Event()

    # ---------------------------------------------------------------- lifecycle
    def start(self):
        if IS_WINDOWS:
            try:
                from winpty import PtyProcess
            except ImportError as exc:
                raise RuntimeError("terminal games on Windows need pywinpty: pip install pywinpty") from exc
            import subprocess
            self._winpty = PtyProcess.spawn(subprocess.list2cmdline(self.cmd), cwd=self.cwd, env=self.env,
                                            dimensions=(self.rows, self.cols))
        else:
            import fcntl
            import pty
            import struct
            import subprocess
            import termios
            master, slave = pty.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", self.rows, self.cols, 0, 0))
            self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=self.env, stdin=slave, stdout=slave,
                                         stderr=slave, start_new_session=True, close_fds=True)
            os.close(slave)
            self._fd = master
        self.last_output = time.time()
        threading.Thread(target=self._reader, daemon=True).start()
        return self

    def _reader(self):
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        while not self._stop.is_set():
            try:
                if self._winpty is not None:
                    data = self._winpty.read(4096)
                    data = data.encode("utf-8", "replace") if isinstance(data, str) else data
                else:
                    data = os.read(self._fd, 4096)
            except (OSError, EOFError):
                break
            if not data:
                break
            text = dec.decode(data)
            with self.lock:
                self.screen.feed(text)
                self.bytes_in += len(data)
                self.last_output = time.time()

    def alive(self):
        if self._winpty is not None:
            return self._winpty.isalive()
        return self.proc is not None and self.proc.poll() is None

    def write(self, data):
        try:
            if self._winpty is not None:
                self._winpty.write(data.decode("utf-8", "replace"))
            else:
                os.write(self._fd, data)
            return True
        except OSError:
            return False

    def snapshot(self):
        with self.lock:
            return list(self.screen.display), self.screen.cursor

    def wait_quiet(self, quiet=0.06, timeout=1.5, since_bytes=None, first=0.5):
        """Wait until the game stops drawing (no output for `quiet` s) or timeout. Bounded.
        since_bytes: byte count before a key was sent; first wait (up to `first` s) for the game to answer it,
        so a snapshot is never taken before the redraw has started."""
        t0 = time.time()
        if since_bytes is not None:
            while self.bytes_in == since_bytes and time.time() - t0 < first:
                time.sleep(0.005)
        while time.time() - t0 < timeout:
            if time.time() - self.last_output >= quiet:
                return True
            time.sleep(0.01)
        return False

    def close(self):
        self._stop.set()
        if self._winpty is not None:
            try:
                self._winpty.terminate(force=True)
            except Exception:
                pass
        else:
            from roguebot.platform.process import stop
            stop(self.proc, grace=1.0)
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
