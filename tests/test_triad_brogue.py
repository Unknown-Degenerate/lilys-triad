import cv2
import numpy as np
import pytest
from roguebot.games.brogue import read_board
from roguebot.games.adom_runtime import steam_api, game_env


@pytest.mark.parametrize("w,h", [(1400,646),(1407,662)])
def test_brogue_map_only(w,h):
    img = np.zeros((h,w,3),np.uint8)
    def stamp(x,y):
        a,b = x*w//100,y*h//34
        cv2.putText(img, "@", (a,b+14), cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
    assert read_board(img)[1] is None
    stamp(0,0)
    stamp(3,10)
    stamp(55,33)
    assert read_board(img)[1] is None
    stamp(51,16)
    board,pos,score = read_board(img)
    assert pos == (30,13),score
    assert board.shape[:2] == (29*(h//34),79*(w//100))
    if w == 1400:
        stamp(70,10)
        assert read_board(img)[1] is None


def test_adom_library(tmp_path,monkeypatch):
    monkeypatch.setenv("ROGUEBOT_DOCKER","1")
    (tmp_path/"libsteam_api.so").write_bytes(b"\x7fELF\x02")
    with pytest.raises(FileNotFoundError):
        steam_api(tmp_path)
    sub = tmp_path/"runtime x86"
    sub.mkdir()
    lib = sub/"libsteam_api.so"
    lib.write_bytes(b"\x7fELF\x01\x01"+bytes(12)+b"\x03\x00")
    assert steam_api(tmp_path)==lib
    assert game_env(tmp_path,{"LD_LIBRARY_PATH":"/old"})["LD_LIBRARY_PATH"]==str(sub)+":/old"


def test_window_uses_sdl_child(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from roguebot.games.brogue import wait_client
    monkeypatch.setattr("roguebot.games.brogue.client_rect", lambda xid: (260,221,1400,646))
    ctl = Mock()
    ctl._run.side_effect = [
        SimpleNamespace(stdout="0x11 0 90 0 0 1400 646 host Brogue\n0x22 0 91 0 0 1400 646 host Brogue CE"),
        SimpleNamespace(stdout="WINDOW=34\nX=260\nY=221\nWIDTH=1400\nHEIGHT=646\nSCREEN=0")]
    monkeypatch.setattr("os.getpgid",lambda pid: 66 if pid==91 else 90)
    game = Mock()
    game.keys.ctl = ctl
    game.proc.pid = 66
    wait_client(game)
    ctl.set_target_pid.assert_called_once_with(91)
    assert game.client == (260,221,1400,646)


def test_track_weak_match_only_when_supported():
    from roguebot.games.brogue import select_player
    scores = np.zeros((29,79), np.float32)
    scores[25,38] = .699
    assert select_player(scores)[0] is None
    assert select_player(scores,(38,26),(0,-1))[0] == (38,25)
    assert select_player(scores,(38,26),(1,0))[0] is None
    assert select_player(scores,(38,25),(0,-1))[0] == (38,25)
    scores[3,4] = .66
    assert select_player(scores,(38,26),(0,-1))[0] is None
    scores[:] = 0
    assert select_player(scores,(38,26),(0,-1))[0] is None
