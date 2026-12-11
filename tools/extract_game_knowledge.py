#!/usr/bin/env python3
"""Extract gameplay knowledge (monsters, weapons, items, seeds, ...) from the
Monster Lily Linux binary and write game_knowledge.json.

The game is a Nuitka-compiled Python program. Its text tables (names and
descriptions) sit in the binary as plain constant strings, in the order the
source defines them. This script only reads those strings; it does not run or
modify the game, and it does not recover numeric stats (HP, damage, ...), which
live in compiled code.

Usage:  python3 extract_game_knowledge.py /path/to/monsterlily game_knowledge.json
"""
import json
import re
import sys

binary = sys.argv[1] if len(sys.argv) > 1 else "monsterlily"
out_path = sys.argv[2] if len(sys.argv) > 2 else "game_knowledge.json"

data = open(binary, "rb").read()
txt = [r.decode("latin-1") for r in re.findall(rb"[\x20-\x7e]{3,}", data)]

ALIAS = re.compile(r"a[A-Z0-9_]+")           # table-name tokens, e.g. aFLUID_NAMES
ENGLISH = re.compile(r"a[A-Z0-9_]+_ENGLISH")


def markup(s):
    s = re.sub(r"<br\s*/?>", " ", s)
    s = re.sub(r"</?[a-z]+>", "", s)
    return re.sub(r"\s+", " ", s).strip()


# ---- locate the English table block -------------------------------------
start = next(i for i, t in enumerate(txt) if t == "aLABEL_ENGLISH")
first = {}
for i, t in enumerate(txt):
    if i >= start and ENGLISH.fullmatch(t):
        first.setdefault(t, i)
order = sorted(first.items(), key=lambda kv: kv[1])
seg, rawseg = {}, {}
prev = start
for name, i in order:
    raw = txt[prev + 1:i]
    cut = max([k for k, t in enumerate(raw) if ALIAS.fullmatch(t)] or [-1])
    seg[name[1:-8]] = raw[cut + 1:]      # strip leading 'a' and '_ENGLISH'
    rawseg[name[1:-8]] = raw
    prev = i


def pairs(tokens):
    """['aKey','uDisplay','aKey2',...] -> [(key, display)]."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("a") and not t.startswith("udict"):
            key = t[1:]
            disp = key
            if i + 1 < len(tokens) and tokens[i + 1].startswith("u") \
                    and not tokens[i + 1].startswith("udict"):
                disp = tokens[i + 1][1:]
                i += 1
            out.append((key, disp))
        i += 1
    return out


def unprefix(t):
    """Nuitka stores short strings with a 1-char type prefix ('a' ascii, 'u' unicode).
    Indented multi-line strings come without one."""
    return t if (not t or t[0] == " " or t[0] not in "au") else t[1:]


def blocks(tokens):
    """Description tokens -> list of text blocks (blank-line separated)."""
    cur, res = [], []
    for t in tokens:
        if t.startswith("udict"):
            continue
        t = unprefix(t)
        if not t.strip():
            if cur:
                res.append(markup(" ".join(cur)))
                cur = []
        else:
            cur.append(t)
    if cur:
        res.append(markup(" ".join(cur)))
    return [b for b in res if b]


def find(descs, kw):
    return next((d for d in descs if kw.lower() in d.lower()), None)


K = {}

# ---- seeds ---------------------------------------------------------------
key_items = [unprefix(t) for t in seg["DESCRIPTION_KEY_ITEMS"]]
def key_item(name):
    i = key_items.index(name)
    return markup(key_items[i + 1]) if i + 1 < len(key_items) else None
K["seeds"] = {
    "LifeSeed": {"name": "Life Seed", "effect": key_item("LifeSeed")},
    "MelonSeed": {"name": "Melon Seed", "effect": markup(key_item("MelonSeed"))},
    "note": "Eaten with the Swallow command (SwallowSeedCommand).",
}
K["key_items"] = {k: key_item(k) for k in
                  ["Key", "MagicBox", "ItemPile", "PictureBook", "Crystal", "LoveNote"]
                  if k in key_items}

# ---- weapons ---------------------------------------------------------------
wd = blocks(seg["DESCRIPTION_WEAPONS"])
W = [("Fist", "Your natural weapon"), ("Cane", "wooden cane"), ("Claw", "consecutive attacks"),
     ("Triple Razor", "Triple-bladed"), ("Hammer", "large hammer"), ("Devil's Maul", "twisted spikes"),
     ("Battle Fan", "strafe attacks"), ("Whip", "up to 4 tiles"), ("Scorpion Whip", "up to 5 tiles"),
     ("Royal Cleaver", "mammalian genocide"), ("Axe", "hack at multiple"), ("Spear", "pole-arm"),
     ("Holy Lance", "Divine weapon"), ("Dagger", "attack twice")]
K["weapons"] = {n: find(wd, kw) for n, kw in W}
K["weapons"]["_names_in_game"] = [unprefix(t) for t in seg["WEAPONS_LABELS"][3:]]
K["throw_weapons"] = {
    "Steel Egg": find(blocks(seg["DESCRIPTION_THROW_WEAPONS"]), "never miss"),
    "Massage Egg": find(blocks(seg["DESCRIPTION_THROW_WEAPONS"]), "massage egg"),
}

# ---- staffs / charms (shards) ---------------------------------------------
sd = blocks(seg["SHARD_ACTION_DESCRIPTIONS"])
S = {"Jolt": "shocked", "Fireball": "ball of flame", "Creamy": "Sprays a monster with cream",
     "Petrify": "into stone", "Blink": "visible location", "Healing": "Heals the wielder",
     "Poison": "strong poison", "Shatter": "Must target stone", "Burning": "Bonds you with fire",
     "Sprout": "sprout a giant", "DimMak": "Death-point", "Gag": "Gags nearby",
     "Warp": "somewhere random", "Aegis": "magic barrier", "Volcano": "volcano",
     "Gore": "Softens a monster"}
K["staffs_and_charms"] = {k: find(sd, v) for k, v in S.items()}
_j = K["staffs_and_charms"]
if _j["Jolt"] and "Hurls a ball of flame" in _j["Jolt"]:      # two entries share one block
    a, b = _j["Jolt"].split("Hurls", 1)
    _j["Jolt"], _j["Fireball"] = a.strip(), "Hurls" + b
K["staffs_and_charms"]["_names_in_game"] = [t[1:] for t in seg["SHARD_NAMES"] if t.startswith("u")]

# ---- fluids (potions), toys, stones, eggs, brands -------------------------
fn = [d for _, d in pairs(seg["FLUID_NAMES"])]
fd = blocks(seg["FLUID_DESCRIPTIONS"])
K["fluids"] = dict(zip(fn, fd)) if len(fn) == len(fd) else {"names": fn, "descriptions": fd}
tn = [d for _, d in pairs(seg["TOY_NAMES"])]
td = blocks(seg["TOY_DESCRIPTIONS"])
K["toys"] = dict(zip(tn, td)) if len(tn) == len(td) else {"names": tn, "descriptions": td}
K["gemstones"] = sorted({d.strip() for _, d in pairs(seg["STONE_NAMES"]) if d != "Unknown"})
K["eggs_thrown_or_used"] = [d.strip() for _, d in pairs(seg["EGG_NAMES"])]
K["weapon_brands_ink"] = [d.strip() for _, d in pairs(seg["INK_NAMES"]) if d.strip() != "Unknown"]

# ---- monsters --------------------------------------------------------------
mp = pairs(seg["MONSTER_NAMES"])
NON_HOSTILE = {"Dummy", "DummyFlyer", "Player", "You", "Doll", "Penis", "Tail", "Out"}
mdesc = blocks(seg["MONSTER_DESCRIPTIONS"])
# (keyword in description, confidence) per monster key. Only distinctive text is matched;
# anything without a confident match is left unmapped rather than guessed.
MD = {
 "Tree": ("A tree.", "high"), "Snake": ("venomous serpent", "high"),
 "Melon": ("dark melon", "high"), "Rattlesnake": ("snake with a rattle", "high"),
 "Ahegao": ("floating head", "high"), "Kobold": ("dog-faced", "high"),
 "KoboldChief": ("most cunning of the Kobolds", "high"),
 "Nymph": ("pretty Hanwu girl", "medium"), "Cordella": ("dolls murder", "high"),
 "SlimeGirl": ("made of goo", "high"), "Healer": ("fox-like healer", "high"),
 "Goodboye": ("heart eating dogs", "medium"), "Ghoul": ("plaything", "medium"),
 "Wraith": ("slip through walls", "medium"), "ProteinGolem": ("iron and rare minerals", "high"),
 "Dreadnut": ("on wheels", "medium"), "Mimic": ("shapeshifter", "medium"),
 "Succufaerie": ("Tiny temptress", "medium"), "Naga": ("Snake humanoid", "high"),
 "Urvine": ("plant horror", "high"), "MonsterLily": ("young, feral Lily", "high"),
 "PoisonLily": ("poison arts", "high"), "NagaBard": ("Elite unit of the Nagas", "high"),
 "Centaur": ("horse bottom", "high"), "Giant": ("towering titan", "medium"),
 "StrongFat": ("masked grappler", "medium"), "HeavyChampion": ("burning lariat", "medium"),
 "Lamia": ("Mother of serpents", "medium"), "Manticore": ("Winged leopard", "high"),
 "Salamander": ("red lizard", "high"), "Medusa": ("flesh to stone", "high"),
 "Manjackal": ("Jackal-headed", "high"), "Igor": ("mustached", "medium"),
 "Pudding": ("cinnamon", "medium"), "AmosKing": ("master of teleportation", "high"),
 "Samson": ("seeking the Amulet", "high"), "Coffin": ("sealed coffin", "high"),
 "ReptileEgg": ("reptile egg", "high"), "Cerberus": ("three-headed hound", "high"),
 "Stinger": ("large scorpion", "medium"), "Alligator": ("drags you along", "medium"),
 "Ruined": ("old adventurer", "medium"), "Angel": ("clad in divinity", "medium"),
 "Fleshi": ("succubus of cream", "medium"),
 "Doll": ("Companion doll", "high"), "Player": ("You are Lily", "high"),
 "Qarinah": ("gone mad with lust", "medium"), "Sphinx": ("winged giantess", "low"), "Imp": ("servant to chaos", "medium"),
}
monsters = {}
for key, disp in mp:
    if key in ("Penis", "Tail", "Out"):
        continue
    entry = {"name": disp, "hostile": key not in NON_HOSTILE}
    if key in MD:
        kw, conf = MD[key]
        d = find(mdesc, kw)
        if d:
            entry["description"] = d
            entry["match_confidence"] = conf
    monsters[key] = entry
K["monsters"] = monsters
_used = {m.get("description") for m in monsters.values()}
K["monster_descriptions_unmatched"] = [d for d in mdesc if d not in _used
                                      and "classes positive" not in d and d != "Test"
                                      and d != "Too big to be useful."]

# ---- monster actions / behaviours -----------------------------------------
act = pairs(seg["MONSTER_ACTION_NAMES"])
K["monster_actions"] = [{"id": k, "name": d} for k, d in act]
K["monster_action_effect_strings"] = blocks(seg["MONSTER_ACTION_DESCRIPTIONS"])
K["monster_action_examples_reliable"] = {
    "Venomous Bite": "Poison.", "Hot Spit": "Fire. Cannot evade.",
    "Poison Spit": "Poison. Cannot evade.", "Swoop": "Swoops from 2 tiles away.",
    "Steal": "Steals an item.", "Dolls": "Companion dolls.", "Teleport": "Teleport.",
    "Egg Lay": "Lays a clutch of eggs.", "Breath of Sand": "Blinding storm.",
    "Triple Fang": "Three bites.", "Hell-bind": "Binds to you.", "Guard": "Stands watch.",
}
names = set()
for t in txt:
    for m in re.findall(r"\ba([A-Z][A-Za-z0-9]{3,40})\b", t):
        names.add(m)
K["ai_and_behavior_classes"] = sorted(n for n in names if n.endswith(("Behavior", "Ai")))
K["status_effect_classes"] = sorted(n[:-6] for n in names if n.endswith("Status") and len(n) > 6)

# ---- 'examine' phrases shown for monsters ---------------------------------
K["monster_property_phrases"] = [markup(t) for t in
    [unprefix(x) for x in rawseg["STATUS_NAMES"]]
    if t.endswith(".") and len(t) < 60 and not t.isupper() and not t.startswith("DESC")]

K["_about"] = ("Generated from the game binary's text tables. Numeric stats (HP, damage, "
               "speed) are not recoverable this way. match_confidence marks how sure the "
               "description->monster pairing is; unmatched descriptions are listed separately.")
json.dump(K, open(out_path, "w"), indent=2, ensure_ascii=False)
print("wrote", out_path)
for k, v in K.items():
    print(f"  {k}: {len(v) if hasattr(v,'__len__') else v}")
