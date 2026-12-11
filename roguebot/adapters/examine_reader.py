"""Parse the monster 'Examine' card (a dialog) into numbers.

Card layout (rows of the dialog, blank rows separate paragraphs):
    NAME
    description (1-2 lines, may wrap)         [more description paragraphs]
    Has not noticed you.                      (or "Has noticed you.")
    HP: n / ATK: [lo,hi] / AC: n / HIT: n
    <attack name>                             optional, repeated
      Special: <effect>
The monster's glyph is the highlighted cell in the left-hand legend (column 1, row 5).
"""
import re

_BORDER = re.compile(r"^[\s|\-+?_=]*$")
_HP = re.compile(r"^HP:\s*(\d+)")
_ATK = re.compile(r"^ATK:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]")
_AC = re.compile(r"^AC:\s*(-?\d+)")
_HIT = re.compile(r"^HIT:\s*(-?\d+)")
LEGEND_CELL = (30, 180, 30, 36)          # x, y, w, h in 1920x1080 space: first legend glyph


def clean_lines(text):
    """Dialog text -> lines without the frame; blank rows stay as '' (paragraph breaks)."""
    out = []
    for ln in text.split("\n"):
        ln = ln.strip().strip("|").strip()
        out.append("" if _BORDER.match(ln) else " ".join(ln.split()))
    return out


def parse_card(text):
    """-> dict(name, description, noticed, hp, atk, ac, hit, attacks) or None if this is not an examine card."""
    paras, cur = [], []
    for ln in clean_lines(text):
        if ln:
            cur.append(ln)
        elif cur:
            paras.append(cur)
            cur = []
    if cur:
        paras.append(cur)
    stats_at = next((i for i, p in enumerate(paras) if any(_HP.match(ln) for ln in p) and any(_ATK.match(ln) for ln in p)), None)
    if stats_at is None or stats_at == 0:
        return None
    card = {"name": paras[0][0].title() if paras[0][0].isupper() else paras[0][0],
            "description": "", "noticed": None, "attacks": []}
    desc = []
    for p in paras[1:stats_at]:
        joined = " ".join(p)
        if "noticed you" in joined:
            card["noticed"] = "not noticed" not in joined
        else:
            desc.append(joined)
    card["description"] = " ".join(desc)
    for ln in paras[stats_at]:
        for key, rx in (("hp", _HP), ("ac", _AC), ("hit", _HIT)):
            m = rx.match(ln)
            if m:
                card[key] = int(m.group(1))
        m = _ATK.match(ln)
        if m:
            card["atk"] = [int(m.group(1)), int(m.group(2))]
    if "hp" not in card or "atk" not in card:
        return None
    for p in paras[stats_at + 1:]:
        name, special, kind = None, None, None
        for ln in p:
            if ln.startswith("Type:"):
                kind = ln[len("Type:"):].strip()
            elif ln.startswith("Special:"):
                special = ln[len("Special:"):].strip()
            elif special is not None:
                special += " " + ln                      # wrapped special text
            elif name is None:
                name = ln
        if name or special:
            card["attacks"].append({"name": name, "special": special, **({"type": kind} if kind else {})})
    return card


def legend_glyph(frame, glyph_reader):
    """Character in the highlighted legend slot ('' when unreadable)."""
    for row in glyph_reader.read_rows(frame, *LEGEND_CELL):
        for c, _ in row["keys"]:
            if c == 1:
                return row["chars"][c - row["col0"]]
    return ""
