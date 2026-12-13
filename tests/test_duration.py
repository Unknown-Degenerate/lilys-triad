import os
from pathlib import Path
import subprocess

import pytest
from roguebot.training.motion import rollouts

ROOT = Path(__file__).resolve().parents[1]


def test_deadline_includes_checkpoint_and_rounds_up():
    assert list(rollouts(8192, None)) == list(range(32))
    assert list(rollouts(0, .5, iter([20,920,1820]).__next__)) == [0,1]
    assert list(rollouts(0, 1, iter([0,2500,4000]).__next__)) == [0,1]
    assert list(rollouts(0, .001, iter([0,100]).__next__)) == [0]


def launch(tmp_path, args, stdin=""):
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/bash
if [[ $1 == build ]]; then echo building; exit 0; fi
while [[ $# -gt 0 && $1 != -ec ]]; do shift; done
shift
body=$1
shift
export VARIANT=base HOME="$PWD"
bash -ec "${body%exec python*} printf 'arg=%s\\n' \"\\${opts[@]}\"" "$@"
""")
    docker.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path)+":"+os.environ["PATH"])
    env.pop("RESUME_FROM",None)
    return subprocess.run(["bash","rebuild_bots.sh",*args],cwd=ROOT,input=stdin,text=True,
                          capture_output=True,env=env,timeout=8)


@pytest.mark.parametrize("game", ["adom","brogue","nethack","rogue","monsterlily","cavesofqud","cogmind","rogueelements"])
def test_game_choice(tmp_path,game):
    r=launch(tmp_path,["train",game,"2^13",str(tmp_path)])
    assert r.returncode==0 and f"arg={game}" in r.stdout and "arg=8192" in r.stdout, (r.stdout,r.stderr)


def test_hour_menu(tmp_path):
    r=launch(tmp_path,[],"11\n2\n2\n0.5\n\n")
    assert r.returncode==0 and "arg=--hours" in r.stdout and "arg=0.5" in r.stdout, (r.stdout,r.stderr)


@pytest.mark.parametrize("budget",["0","-1h","0.0h","NaN","128","257","2^63","768"])
def test_reject_invalid_before_docker(tmp_path,budget):
    r=launch(tmp_path,["train","nethack",budget])
    assert r.returncode!=0 and "building" not in r.stdout
