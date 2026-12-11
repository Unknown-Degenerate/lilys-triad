#!/usr/bin/env python3
"""Enchantment reward: ordering, the 'new best only' rule and drop protection.

  python3 tests/test_enchant_tracker.py        (no game, no opencv needed)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "roguebot", "adapters"))
from enchant_tracker import EnchantTracker   # noqa: E402


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        check.failed = True


check.failed = False
it = lambda name, qty=1: {"name": name, "qty": qty}
T = lambda: EnchantTracker(scale=1.0, exponent=1.25)

t = T()
v = t.value
check(t.level("+2 Holy Lance") == 2 and t.level("Holy Lance") == 0 and t.level("Glow Blue") == 0, "level parsed from the name prefix")
check(2 * v(1) < v(2) < 2.5 * v(1), "one +2 is slightly more than two +1")
check(v(1) + v(2) < v(3) < 1.3 * (v(1) + v(2)), "one +3 is slightly more than +1 and +2")
check(3 * v(1) < v(3) and v(1) + v(3) < v(4) and 2 * v(2) < v(4), "+3 > three +1; +4 > +1 and +3 and > two +2")

# new best only; both tabs needed
t = T()
check(t.observe("Items", [it("+1 Dagger")]) == 0, "no reward while only one tab has been read")
g1 = t.observe("Equip", [it("Fist")])
check(abs(g1 - v(1)) < 1e-9, "first +1 item pays value(1)")
check(t.observe("Items", [it("+1 Dagger")]) == 0, "re-reading the same inventory pays nothing")
g2 = t.observe("Items", [it("+1 Dagger"), it("+1 Cap")])
check(abs(g2 - v(1)) < 1e-9, "a second +1 item pays value(1)")

# drop protection
t.invalidate()
t.observe("Items", []); t.observe("Equip", [it("Fist")])
check(t.observe("Items", [it("+1 Dagger")]) == 0 and t.observe("Items", [it("+1 Dagger"), it("+1 Cap")]) == 0,
      "dropping everything and picking the same items up again pays nothing")
g = t.observe("Items", [it("+1 Dagger"), it("+1 Cap"), it("+1 Ring")])
check(abs(g - v(1)) < 1e-9, "only the step above the previous best pays")

# upgrade by enchant scroll pays the difference; swapping to a lower item pays nothing
t = T(); t.observe("Items", [it("+1 Holy Lance")]); t.observe("Equip", [])
g = t.observe("Items", [it("+2 Holy Lance")])
check(abs(g - (v(2) - v(1))) < 1e-9, "+1 -> +2 enchant pays the difference")
check(t.observe("Items", [it("+1 Holy Lance")]) == 0 and t.observe("Items", [it("+2 Holy Lance")]) == 0, "losing then regaining +2 pays nothing")

# equipped items count; moving an item between tabs does not double count
t = T(); t.observe("Items", [it("+2 Holy Lance")]); t.observe("Equip", [it("Ragged Skirt")])
b = t.best
t.invalidate(); t.observe("Items", []); g = t.observe("Equip", [it("+2 Holy Lance")])
check(g == 0 and abs(t.best - b) < 1e-9, "equipping the +2 lance (Items -> Equip) is not new value")

# scale / reset
t = EnchantTracker(scale=5.0, exponent=1.25); t.observe("Items", [it("+1 A")]); g = t.observe("Equip", [])
check(abs(g - 5.0) < 1e-9, "scale 5 -> first +1 item = +5.0")
t.reset(); check(t.best == 0 and not t.ready(), "reset clears the record for a new episode")
check(EnchantTracker.is_enchant_message("+1 Holy Lance -> +2 Holy Lance") and not EnchantTracker.is_enchant_message("You see a +1 dagger"),
      "enchant message recognised")


def test_all_checks_passed():
    assert not check.failed          # the checks above run at import time


if __name__ == "__main__":
    sys.exit(1 if check.failed else 0)
