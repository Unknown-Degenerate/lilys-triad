import pytest
from roguebot.games.base import GameAdapter, DEAD
from roguebot.games.profiles import load_profile, resolve_executable, ACTIONS
from roguebot.games.env import MonsterLilyLow
from roguebot.training.motion import KEYS, displacement


@pytest.mark.parametrize("game", ["rogue","nethack","adom","brogue","cavesofqud","cogmind","rogueelements","monsterlily"])
def test_movement_contract(game, tmp_path, monkeypatch):
    profile = load_profile(game)
    names = MonsterLilyLow.ACTION_NAMES if game == "monsterlily" else ACTIONS
    assert len({names.index(key) for key in KEYS}) == 9
    assert all(profile["keys"].get(key) for key in KEYS)
    exe = profile["executables"]["linux"][0].replace("*","example")
    (tmp_path/"bin").mkdir()
    path = tmp_path/"bin"/exe
    path.touch()
    helper = tmp_path/"unrelated"
    helper.touch()
    helper.chmod(0o755)
    monkeypatch.setattr("roguebot.games.profiles.IS_WINDOWS",False)
    monkeypatch.setattr("shutil.which",lambda _: "/usr/bin/wine")
    cmd, cwd = resolve_executable(profile,str(tmp_path))
    assert str(path) in cmd and cwd == str(path.parent)
    if game == "cogmind":
        assert cmd[0] == "wine"


def test_camera_movement():
    assert displacement((1,2),(1,1),"N")
    assert not displacement((1,2),(2,2),"N")
    assert not displacement((1,2),(1,1),"WAIT")
    before = ["##..#.#","#.##.##","..#..##","##.#..."]
    after = [r[1:]+"." for r in before]
    assert displacement((3,2),(3,2),"E",before,after)
    assert not displacement((3,2),(3,2),"E",before,before)


def test_rogue_combat():
    adapter = GameAdapter(load_profile("rogue"))
    assert adapter.prompt_key("the kestrel hit-more-") == "space"
    assert adapter.classify_text("Level: 1 Gold: 0 Hp: 0(12) Str: 16") == DEAD
    assert not adapter.classify_text("Level: 1 Gold: 0 Hp: 10(12) Str: 16")
