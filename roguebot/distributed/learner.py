"""Learner container: take a task, lease actor slots, train, save to the shared model folder, repeat forever."""
import os
import socket
import time
import traceback

from .coordinator import Client


def run(coord_url=None, n_slots=None, models_root=None, log=print):
    coord_url = coord_url or os.environ.get("COORDINATOR_URL", "http://coordinator:8765")
    n_slots = int(n_slots or os.environ.get("LEARNER_SLOTS", "6"))
    models_root = models_root or os.environ.get("ROGUEBOT_MODELS", "/shared/models")
    me = os.environ.get("LEARNER_ID") or f"learner-{socket.gethostname()}"
    c = Client(coord_url)
    authkey = os.environ.get("ROGUEBOT_AUTHKEY", "roguebot-dev-key").encode()
    from roguebot.training.trainer import train_tier
    from .remote_vec import RemoteVecEnv
    while True:
        try:
            task = c.post("/task/next", {"learner": me})["task"]
        except Exception as exc:
            log(f"[Learner] coordinator unreachable: {exc}")
            time.sleep(20)
            continue
        if not task:
            time.sleep(30)
            continue
        log(f"[Learner] task {task['id']}: {task['game']}/{task.get('variant')} {task['tier']} "
            f"{task['steps']} steps mode={task.get('mode')} focus={task.get('focus')}")
        slots, t0 = [], time.time()
        while not slots and time.time() - t0 < 600:             # wait up to 10 min for actors
            try:
                slots = c.post("/lease", {"learner": me, "n": n_slots})["slots"]
            except Exception:
                slots = []
            if not slots:
                time.sleep(15)
        if not slots:
            c.post("/task/done", {"id": task["id"], "ok": False, "note": "no actor slots"})
            continue
        spec = dict(game=task["game"], variant=task.get("variant", "base"), tier=task["tier"],
                    focus=task.get("focus"), models_root=models_root, game_dir=task.get("game_dir"))

        def replace():
            try:
                got = c.post("/lease", {"learner": me, "n": len(slots) + 1})["slots"]
                used = {s["id"] for s in slots}
                return next((s for s in got if s["id"] not in used), None)
            except Exception:
                return None

        vec = None
        try:
            vec = RemoteVecEnv(slots, spec, authkey, replace=replace, log=log)
            train_tier(spec, task["steps"], vec_env=vec, mode=task.get("mode", "new"), log=log)
            c.post("/task/done", {"id": task["id"], "ok": True})
        except Exception as exc:
            log(f"[Learner] task failed: {exc}\n{traceback.format_exc(limit=5)}")
            try:
                c.post("/task/done", {"id": task["id"], "ok": False, "note": str(exc)[:300]})
            except Exception:
                pass
        finally:
            try:
                c.post("/release", {"learner": me})
            except Exception:
                pass
