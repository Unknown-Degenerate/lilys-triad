"""Local retrain requests (no coordinator): appended to <data>/<game>/<variant>/retrain_requests.jsonl and
consumed by `roguebot train --forever` / the play loop's on_retrain hook."""
import json
import os
import time


def append_requests(folder, game, reqs):
    if not reqs:
        return
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "retrain_requests.jsonl"), "a", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(dict(r, game=game, t=time.time())) + "\n")


def take_requests(folder):
    """Read and clear the pending requests (rename first, so a writer never loses a line)."""
    path = os.path.join(folder, "retrain_requests.jsonl")
    if not os.path.exists(path):
        return []
    tmp = path + f".{os.getpid()}.taking"
    try:
        os.replace(path, tmp)
    except OSError:
        return []
    out = []
    with open(tmp, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    os.remove(tmp)
    return out
