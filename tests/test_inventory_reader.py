#!/usr/bin/env python3
"""Regression test: the glyph reader + inventory reader on six real inventory screens.

  python3 tests/test_inventory_reader.py        (needs opencv + numpy only)
"""
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "roguebot", "adapters"))
import glyph_reader as gr          # noqa: E402
import inventory_reader as ir      # noqa: E402

I = ir.InventoryReader(gr.GlyphReader(gr.GlyphDictionary(learned_path=os.devnull)))
frame = lambda n: cv2.imread(os.path.join(HERE, "frames", n + ".png"))


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        check.failed = True


check.failed = False

lst = I.read_list(frame("inventory_exemple"))
names = [(i["key"], i["name"], i["qty"], i["kind"]) for i in lst["items"]]
check(lst["tab"] == "Items" and len(names) == 11, "Items tab: 11 items")
check(("n", "+2 Holy Lance", 1, "weapon") in names, "item letters are read (n = +2 Holy Lance)")
check(("m", "Glow Blue", 2, "consumable") in names and ("a", "Steel Egg", 4, "other") in names, "quantities (x2, x4) are split off")
check(I.read_list(frame("exemple_equiped_inventory"))["tab"] == "Equip", "Equip tab detected")
check(I.read_list(frame("brands_inventory_example"))["tab"] == "Brands", "Brands tab detected")

d = I.read_detail(frame("weapon_examplo_equip_drop_help"))
check(d["atk"] == (12, 16) and d["hit"] == 2 and d["lvr"] == 4 and d["level_too_low"], "weapon: ATK [12,16], HIT 2, LVR 4, level too low")
check(d["hotkeys"] == {"u": "Equip", "d": "Drop", "h": "Help"} and d["brands"] == (0, 3), "weapon: hotkeys u/d/h, brands 0/3")
d = I.read_detail(frame("equip_remove_help_armor"))
check(d["ac"] == 10 and d["equipped"] and "u" not in d["hotkeys"] and d["gemstones"] == (0, 3), "armour: AC 10, equipped, remove only, gemstones 0/3")
d = I.read_detail(frame("remove_destroy_charm"))
check(d["charges"] == (0, 1) and d["hotkeys"].get("x") == "Destroy", "charm: charges 0/1, destroy")


def test_target_menu_without_tabs():
    def row(number, text, color=(255, 255, 250)):
        chars = list(text)
        return {"row": number, "col0": 34, "chars": chars, "fg": [color] * len(chars),
                "keys": [], "unknown": 0, "ncols": len(chars)}

    rows = [
        row(4, "Identify which item? |"),
        row(6, "c ! Thick Silver |", (10, 106, 250)),
        row(7, "d ! Cloud White |", (10, 106, 250)),
    ]

    class Glyphs:
        def read_rows(self, frame, *rect):
            return rows

    reader = ir.InventoryReader(Glyphs())
    assert reader.read_list(object()) is None       # ordinary inventories still require tabs
    target = reader.read_target_list(object())
    assert [(i["key"], i["name"], i["kind"]) for i in target["items"]] == [
        ("c", "Thick Silver", "consumable"), ("d", "Cloud White", "consumable")]


def test_all_checks_passed():
    assert not check.failed          # the checks above run at import time


if __name__ == "__main__":
    sys.exit(1 if check.failed else 0)
