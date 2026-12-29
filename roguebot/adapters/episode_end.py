"""Verify a suspected end without giving the policy extra decisions during the transition."""

import os
import re
from pathlib import Path
import time


def zero_hp(state):
    ui = state.get("ui") or {}
    return (
        state.get("screen_type") == "GAMEPLAY"
        and ui.get("valid") is True
        and ui.get("hp") == 0
        and (ui.get("max_hp") or 0) > 0
    )


def message_outcome(env, frame):
    """Whole, unambiguous lines. A reference to an ending or to a monster's death is insufficient."""
    if frame is None:
        return None
    try:
        text = env.parser._extract_text(frame, psm=6, scale=1) or ""
    except Exception:
        return None
    lines = {" ".join(re.findall("[a-z]+", line.lower())) for line in text.splitlines()}
    death = bool(lines & {"you die", "you died", "you have died"})
    victory = bool(lines & {"victory", "you win", "you won", "you have won"})
    if death == victory:
        return None
    return "DEATH" if death else "VICTORY"


def resolve(env, state, frame):
    """Return state, frame, optional terminal result. Rechecks are passive captures."""
    first = state.get("screen_type", "UNKNOWN")
    uncertain = ("UNKNOWN", "BLANK") + env.TERMINAL_SCREENS
    low = zero_hp(state)
    if first not in uncertain + ("VICTORY", "DEATH") and not low:
        return state, frame, None
    suspect = "zero_hp" if low else first
    start = time.monotonic()
    stable, last, previous_positive = 0, None, False
    frames = []
    previous_message = None

    def evidence(index):
        # Opt in for the diagnostic run only. Never retain a reference to a mutable frame.
        folder = os.environ.get("ML_END_FRAMES")
        if not folder or frame is None or (frames and index == frames[-1][0]):
            return
        try:
            import cv2

            root = Path(folder)
            root.mkdir(exist_ok=True, parents=True)
            name = f"{os.getpid()}-{env.steps}-{int(start * 1e6)}-{index:02}.png"
            if cv2.imwrite(str(root / name), frame):
                frames.append((index, name))
        except Exception as error:
            print(f"[Terminal] Cannot save evidence {error}", flush=True)

    for n in range(65):
        if n in (0, 1, 3, 8, 16, 32):
            evidence(n)
        screen = state.get("screen_type", "UNKNOWN")
        ui = state.get("ui") or {}
        message = None
        if screen in ("UNKNOWN", "PRESS_ANY_KEY") and (n <= 2 or screen != last or previous_message):
            message = message_outcome(env, frame)
            if message and previous_message == message:
                state = dict(state, screen_type=message)
                screen = message
        previous_message = message
        if screen == "DEATH":
            outcome, event, reward = "death", "death", -200.0
            break
        if screen == "VICTORY":
            state = dict(state, screen_type="VICTORY")
            outcome, event, reward = "victory", "victory", float(os.getenv("R_VICTORY", "500"))
            break
        low = low or zero_hp(state)
        recovered = screen == "GAMEPLAY" and ui.get("valid") is True and (ui.get("hp") or 0) > 0
        if not low and screen in ("MODAL", "INVENTORY", "YES_NO_PROMPT", "LOADING"):
            return state, frame, None
        stable = stable + 1 if last == screen else 1
        if recovered and stable >= 2 and last == "GAMEPLAY" and previous_positive:
            return state, frame, None
        if (
            (screen in env.TERMINAL_SCREENS and stable >= 3)
            or n >= (64 if low else 12)
            or time.monotonic() - start > (10 if low else 3)
        ):
            outcome, event, reward = "terminal_unknown", "terminal_unknown", 0.0
            break
        last, previous_positive = screen, recovered
        time.sleep(0.12)
        # Force a fresh parse even if the downsampled frame signature collided.
        env.parser._settled_frame = None
        env.parser.last_frame_hash = None
        env.parser.last_state = None
        state, frame = env.parser.process_frame()
    evidence(n)
    record = dict(
        evidence=[name for _, name in frames],
        outcome=outcome,
        terminal_screen=state.get("screen_type"),
        floor=env.best_floor,
        first_signal=suspect,
        passive_rechecks=n,
        truncated=event == "terminal_unknown",
    )
    env.truncated = record["truncated"]
    env._death_outcome = event == "death"
    env._terminal_record = record
    env._voyeur_event(event)
    print(f"[Terminal] step={env.steps} {record}", flush=True)
    return state, frame, (state, reward, True, record)
