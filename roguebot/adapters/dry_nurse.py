"""Per-episode Dry Nurse checks, sampled on low-level decisions only."""

import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


KIT = Path(__file__).resolve().parent
EVERY = 90
SHORT = 50
LONG = 250
FLAGS = {1: "cycle", 2: "static", 4: "stagnant", 8: "reset_recommended"}


class Sample(ct.Structure):
    _fields_ = [
        ("state", ct.c_ulong),
        ("progress", ct.c_ulong),
        ("action", ct.c_int),
        ("exempt", ct.c_int),
    ]


@lru_cache(maxsize=1)
def native():
    lib = ct.CDLL(str(KIT / "_pbps.so"))
    lib.pbps_size.restype = ct.c_size_t
    lib.pbps_interval.restype = ct.c_uint
    lib.pbps_init.argtypes = [ct.c_void_p]
    lib.pbps_init.restype = None
    lib.pbps_step.argtypes = [ct.c_void_p, Sample]
    lib.pbps_step.restype = ct.c_uint
    if lib.pbps_interval() != EVERY:
        raise ValueError("Native check interval mismatch")
    return lib


def as_json(x):
    if isinstance(x, set):
        return sorted(x)
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(type(x).__name__)


class Nurse:
    def __init__(self):
        self.lib = native()
        self.buf = ct.create_string_buffer(self.lib.pbps_size())
        self.reset()

    def reset(self):
        self.lib.pbps_init(self.buf)
        self.actions = {}
        self.high = {}
        self.steps = 0
        self.progress = 0

    def step(self, before, key, after):
        ui = after.get("ui") or {}
        old = before.get("ui") or {}
        if not self.steps and old.get("valid"):
            for field in ("floor", "level"):
                if old.get(field) is not None:
                    self.high[field] = old[field]
        if ui.get("valid"):
            for field in ("floor", "level"):
                n = ui.get(field)
                if n is not None and n > self.high.setdefault(field, n):
                    self.high[field] = n
                    self.progress += 1
        visible = [
            after.get(k) for k in ("screen_type", "map", "statuses", "inventory")
        ]
        visible += (
            [ui.get(k) for k in ("area", "floor", "hp", "level", "detected")]
            if ui.get("valid")
            else [None]
        )
        sig = int.from_bytes(
            hashlib.blake2b(
                json.dumps(visible, sort_keys=True, default=as_json).encode(),
                digest_size=4,
            ).digest(),
            "big",
        )
        key = str(key).lower()
        rest = (
            key in ("r", "rest")
            and ui.get("valid") is True
            and old.get("valid") is True
            and (ui.get("hp") or 0) > (old.get("hp") or 0)
        )
        flags = self.lib.pbps_step(
            self.buf,
            Sample(
                sig,
                self.progress,
                self.actions.setdefault(key, len(self.actions)),
                int(rest),
            ),
        )
        self.steps += 1
        n = self.steps
        if n % EVERY:
            if flags:
                raise RuntimeError("Detector emitted an off-schedule flag")
            return None
        end = n // LONG * LONG
        review = [end - LONG + 1, end] if end > n - EVERY else None
        record = dict(
            step=n,
            short_window=[n - SHORT + 1, n],
            progress_window=review,
            flags=flags,
            findings=[name for bit, name in FLAGS.items() if flags & bit],
        )
        return record


def configured_nurse():
    mode = os.getenv("ML_DRY_NURSE", "off").lower()
    if mode not in {"off", "observe", "reset"}:
        raise ValueError("ML_DRY_NURSE must be off, observe or reset")
    return mode, None if mode == "off" else Nurse()
