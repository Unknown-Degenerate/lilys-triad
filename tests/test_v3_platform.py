"""Platform layer: Steam discovery + cache, sounds, key encoding, terminal emulator, settings reader."""
import json
import os
import sys

import cv2
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUEBOT_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ROGUEBOT_DATA", str(tmp_path / "data"))
    return tmp_path


def _fake_steam(root, lib2):
    (root / "steamapps" / "common" / "Cogmind").mkdir(parents=True)
    (lib2 / "steamapps" / "common" / "Monster Lily").mkdir(parents=True)
    (root / "steamapps" / "libraryfolders.vdf").write_text(
        '"libraryfolders"\n{\n "0"\n {\n  "path" "%s"\n }\n "1"\n {\n  "path" "%s"\n  "apps" { "1" "2" }\n }\n}\n'
        % (str(root).replace("\\", "\\\\"), str(lib2).replace("\\", "\\\\")))
    (root / "steamapps" / "appmanifest_722730.acf").write_text(
        '"AppState"\n{\n "appid" "722730"\n "name" "Cogmind"\n "installdir" "Cogmind"\n}\n')
    (lib2 / "steamapps" / "appmanifest_999.acf").write_text(
        '"AppState"\n{\n "appid" "999"\n "name" "Monster Lily"\n "installdir" "Monster Lily"\n}\n')


def test_steam_discovery_and_cache(isolated, monkeypatch):
    from roguebot.platform import steam
    root, lib2 = isolated / "Steam", isolated / "Lib2"
    _fake_steam(root, lib2)
    monkeypatch.setenv("ROGUEBOT_STEAM_DIR", str(root))
    info = steam.find_steam(refresh=True)
    assert os.path.samefile(info["root"], root) and len(info["libraries"]) == 2
    assert steam.find_game(["Monster Lily"]).endswith("Monster Lily")
    assert steam.find_game([], ["722730"]).endswith("Cogmind")
    cache = json.load(open(isolated / "cache" / "steam.json"))
    assert len(cache["games"]) == 2                       # both lookups cached
    monkeypatch.setenv("ROGUEBOT_STEAM_DIR", str(isolated / "nowhere"))
    assert steam.find_steam()["root"] == info["root"]     # cache used, candidates not searched again
    import shutil
    shutil.rmtree(root)                                   # stale cache -> rebuilt (and Steam is gone now)
    assert steam.find_steam() is None


def test_steam_dir_override_is_exclusive(tmp_path, monkeypatch):
    from roguebot.platform import steam
    override = tmp_path / "nowhere"
    monkeypatch.setenv("ROGUEBOT_STEAM_DIR", str(override))
    assert steam.steam_candidates() == [str(override)]


def test_sounds_off_without_folder_and_mapped_with_one(tmp_path):
    from roguebot.platform.sound import SoundBoard
    off = SoundBoard(None, log=lambda m: None)
    assert not off.enabled and off.play("victory") is False
    for n in ("Victory-chime.wav", "victory_2.ogg", "death.mp3", "notes.txt"):
        (tmp_path / n).write_bytes(b"")
    sb = SoundBoard(str(tmp_path), log=lambda m: None)
    assert len(sb.files["victory"]) == 2 and sb.has("death") and not sb.has("levelup")
    assert sb.play("levelup") is False                    # no file for the event: silent


def test_key_encoding():
    from roguebot.platform.input import _SC, canonical, key_bytes, split_mods
    assert key_bytes("Return") == b"\r" and key_bytes("Escape") == b"\x1b" and key_bytes("ctrl+x") == b"\x18"
    assert key_bytes(">") == b">" and key_bytes("Up") == b"\x1b[A"
    assert canonical("greater") == ">" and canonical("enter") == "Return"
    assert split_mods("shift+Tab") == (["shift"], "Tab")
    assert all(c in _SC for c in "hjklyubnx") and "KP_5" in _SC


def test_minivt():
    from roguebot.games.terminal import MiniVT
    v = MiniVT(20, 4)
    v.feed("\x1b[2J\x1b[1;1HHP:5\x1b[3;3H@.k\x1b[3;4H\x1b[K\x1b(0q\x1b(B")
    assert v.display[0].startswith("HP:5") and v.display[2].startswith("  @-") and v.cursor == (4, 2)
    v.feed("\x1b[1;1H\x1b[2K")
    assert v.display[0].strip() == ""


def test_settings_reader_real_screenshot():
    from roguebot.adapters.settings_ocr import SettingsFixer, read_settings, wrong_rows
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    f = cv2.imread(os.path.join(ROOT, "tests", "frames", "settings_1280x800.jpg"))
    for img in (f, cv2.resize(f, (1920, 1200))):
        r = read_settings(img)
        assert r["rows"]["Controls"] == "Boomer" and r["rows"]["Icon Graphics"] == "Off"
        assert r["rows"]["Mature Content"] == "Original" and r["rows"]["Auto Pickup"] == "Off"
        assert r["cursor"] == "SFX Volume"
        assert wrong_rows(r) == ["Numpad 5"]                  # Space -> Rest is the only change needed
        assert SettingsFixer().next_key(r) == "Down"


def test_settings_fixer_converges_and_never_touches_volume():
    from roguebot.adapters.settings_ocr import ROWS, SettingsFixer
    values = {"SFX Volume": "70%", "Music Volume": "30%", "Controls": "Zoomer", "Numpad 5": "Space",
              "Auto Pickup": "On", "Mature Content": "Censored", "Icon Graphics": "On"}
    cycle = {"Controls": ["Zoomer", "Boomer"], "Numpad 5": ["Space", "Rest", "Wait"], "Auto Pickup": ["On", "Off"],
             "Mature Content": ["Censored", "Original"], "Icon Graphics": ["On", "Off"]}
    cur, fx = 0, SettingsFixer(log=lambda m: None)
    for _ in range(200):
        reading = {"rows": dict(values), "order": ROWS, "cursor": ROWS[cur]}
        k = fx.next_key(reading)
        if k is None:
            break
        if k == "Down":
            cur += 1
        elif k == "Up":
            cur -= 1
        elif k in ("Left", "Right"):
            row = ROWS[cur]
            assert row not in ("SFX Volume", "Music Volume")
            c = cycle[row]
            values[row] = c[(c.index(values[row]) + (1 if k == "Right" else -1)) % len(c)]
    assert k is None
    assert values["SFX Volume"] == "70%" and values["Music Volume"] == "30%"
    assert (values["Controls"], values["Numpad 5"], values["Auto Pickup"], values["Mature Content"],
            values["Icon Graphics"]) == ("Boomer", "Rest", "Off", "Original", "Off")


def test_options_patch_keeps_volumes(tmp_path):
    from roguebot.adapters.settings_ocr import patch_options
    p = tmp_path / "options-fullgame.json"
    p.write_text(json.dumps({"music_volume": 30, "sfx_volume": 55, "auto_pickup": True, "icon_graphics": True}))
    assert patch_options(str(p), log=lambda m: None)
    d = json.loads(p.read_text())
    assert (d["music_volume"], d["sfx_volume"], d["auto_pickup"], d["icon_graphics"], d["full_screen"]) == (30, 55, False, False, True)


def test_profiles_load_and_keys():
    from roguebot.games.profiles import ACTIONS, list_profiles, load_profile
    names = list_profiles()
    for n in ("rogue", "nethack", "brogue", "adom", "cogmind", "cavesofqud", "rogueelements", "monsterlily"):
        assert n in names
        p = load_profile(n)
        assert p["death"] and p["victory"]
    ml = load_profile("monsterlily")
    assert [ml["keys"][k] for k in ("W", "S", "N", "E", "NW", "NE", "SW", "SE")] == list("hjklyubn")
    assert ml["keys"]["REST"] == "KP_5" and ml["settings"]["Controls"] == "Boomer"
    assert len(ACTIONS) == 20


def test_monsterlily_movement_keys_are_vi_keys():
    src = open(os.path.join(ROOT, "roguebot", "adapters", "monster_lily_env.py"), encoding="utf-8").read()
    assert 'moves = {"UP": "k", "DOWN": "j", "LEFT": "h", "RIGHT": "l"}' in src
    assert '"REST": "KP_5"' in src and '"Up": ' not in src.split("def step")[1].split("t1 = time.time()")[0]


def test_game_signature_changes_with_mod(tmp_path, isolated):
    from roguebot.games.base import game_signature
    from roguebot.training.models import resolve_variant
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "game.exe").write_bytes(b"x")
    a = game_signature(str(tmp_path / "g"))
    assert resolve_variant("x", str(tmp_path / "g"), str(isolated / "data")) == "base"
    (tmp_path / "g" / "mods").mkdir()
    (tmp_path / "g" / "mods" / "newmonster.json").write_text("{}")
    assert game_signature(str(tmp_path / "g")) != a
    assert resolve_variant("x", str(tmp_path / "g"), str(isolated / "data")).startswith("mod-")
