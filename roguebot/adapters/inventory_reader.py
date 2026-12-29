"""Reads Monster Lily's inventory screens exactly (no OCR).

Layout at 1920x1080 (30x36 px cells), measured from captures:
  list dialog  (right)  columns 33-59, rows 3-..:  tabs on row 4, items from row 6,
                        item key at col 34, icon at col 36, name from col 38
  detail dialog (left)  columns 2-28,  rows 3-28:  title, description, stats, hotkeys
Both dialogs draw their text one logical pixel off the global grid; GlyphReader finds
that offset itself.
"""
import re


LIST_RECT = (34 * 30, 4 * 36, 26 * 30, 16 * 36)       # x, y, w, h
DETAIL_RECT = (3 * 30, 4 * 36, 25 * 30, 24 * 36)
TABS = ("Items", "Equip", "Brands")

WEAPON_ICONS = {")"}
ARMOR_ICONS = {"["}
CHARM_ICONS = {"\u25b3", "^"}
CONSUMABLE_ICONS = {"?", "!"}
OTHER_ICONS = {"\u00f7", "\u25cf", "\u00f6"}            # steel egg, seed, stone


def _is_orange(rgb):
    b, g, r = rgb                                        # frames are BGR
    return r > 180 and 60 < g < 190 and b < 90 and r - b > 100


def _brightness(rgb):
    return sum(rgb) / 3.0


class InventoryReader:
    def __init__(self, glyphs):
        self.glyphs = glyphs

    # ---- list dialog -----------------------------------------------------------
    def read_list(self, frame, require_tabs=True):
        """-> {"tab": str|None, "items": [ {key, icon, name, qty, kind, rgb} ]} or None.

        Item-selection dialogs (for example Identify which item?) use the same
        rows but have a title instead of the Items/Equip/Brands tabs.
        """
        rows = self.glyphs.read_rows(frame, *LIST_RECT)
        tab_row = next((r for r in rows if r["row"] == 4), None)
        if not tab_row:
            return None
        text = "".join(tab_row["chars"])
        if require_tabs and "Items" not in text.replace("?", "I") and "Equip" not in text and "Brands" not in text:
            return None
        # active tab = the brightest of the three words
        tab, best = None, -1.0
        for name in TABS:
            i = text.find(name)
            if i >= 0:
                b = _brightness(tab_row["fg"][i])
                if b > best:
                    tab, best = name, b
        items = []
        for r in rows:
            if r["row"] < 6 or r["col0"] != 34:
                continue
            chars = r["chars"]
            if len(chars) < 5 or chars[0] in " [" or "".join(chars).startswith("[tab"):
                continue
            if not _is_orange(r["fg"][0]) or chars[1] != " " or chars[3] != " ":
                continue
            name = "".join(chars[4:]).strip().rstrip("|").strip()      # drop the dialog's right border
            qty = 1
            m = re.search(r"\s+x(\d+)$", name)
            if m:
                qty, name = int(m.group(1)), name[:m.start()]
            icon = chars[2]
            kind = ("weapon" if icon in WEAPON_ICONS else "armor" if icon in ARMOR_ICONS else
                    "charm" if icon in CHARM_ICONS else "consumable" if icon in CONSUMABLE_ICONS else
                    "other")
            items.append({"key": chars[0], "icon": icon, "name": name, "qty": qty, "kind": kind,
                          "rgb": tuple(r["fg"][4]) if len(r["fg"]) > 4 else None, "row": r["row"]})
        return {"tab": tab, "items": items}

    def read_target_list(self, frame):
        """Read an item-selection dialog such as Identify which item? (no tabs)."""
        return self.read_list(frame, require_tabs=False)

    # ---- detail dialog ---------------------------------------------------------
    def read_detail(self, frame):
        """-> dict describing the open item, or None when no detail dialog is shown."""
        rows = self.glyphs.read_rows(frame, *DETAIL_RECT)
        lines = [(r["row"], self.glyphs.row_text(r), r) for r in rows if self.glyphs.row_text(r)]
        if not lines or lines[0][0] != 4:
            return None
        title = lines[0][1]
        equipped = bool(re.search(r"\sE$", title))
        d = {"name": re.sub(r"\sE$", "", title), "equipped": equipped, "description": [],
             "hotkeys": {}, "level_too_low": False}
        stats_started = False
        for _, text, _r in lines[1:]:
            if m := re.match(r"^([a-z]): (\w+)$", text):
                d["hotkeys"][m.group(1)] = m.group(2)
            elif m := re.match(r"^ATK: \[(\d+),\s*(\d+)\]", text):
                d["atk"] = (int(m.group(1)), int(m.group(2))); stats_started = True
            elif m := re.match(r"^HIT: (-?\d+)", text):
                d["hit"] = int(m.group(1)); stats_started = True
            elif m := re.match(r"^USE: (\w+)", text):
                d["use"] = m.group(1); stats_started = True
            elif m := re.match(r"^AC: (-?\d+)", text):
                d["ac"] = int(m.group(1)); stats_started = True
            elif m := re.match(r"^LVR: (\d+)", text):
                d["lvr"] = int(m.group(1)); stats_started = True
                d["level_too_low"] = "too low" in text
            elif m := re.match(r"^Charges: (\d+)/(\d+)", text):
                d["charges"] = (int(m.group(1)), int(m.group(2))); stats_started = True
            elif m := re.match(r"^Brands \((\d+)/(\d+)\)", text):
                d["brands"] = (int(m.group(1)), int(m.group(2))); stats_started = True
            elif m := re.match(r"^Gemstones \((\d+)/(\d+)\)", text):
                d["gemstones"] = (int(m.group(1)), int(m.group(2))); stats_started = True
            elif not stats_started:
                d["description"].append(text)
        d["description"] = " ".join(d["description"])
        return d

    def read(self, frame):
        lst = self.read_list(frame)
        return {"list": lst, "detail": self.read_detail(frame) if lst else None}
