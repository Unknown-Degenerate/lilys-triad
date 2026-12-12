"""Coordinator: task queue + slot registry + global encounter statistics. Standard library only."""
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from roguebot.core.encounters import EncounterTracker

SLOT_TTL = 60.0          # a slot without heartbeat for this long is gone
TASK_TTL = 3600.0 * 6    # a task leased this long without progress report is re-queued


class State:
    def __init__(self, path, games, steps, rounds, log=print):
        self.path, self.log = path, log
        self.lock = threading.Lock()
        self.slots = {}          # slot_id -> {host, port, actor, seen, leased_by}
        self.tasks = []          # queued tasks
        self.running = {}        # task_id -> task (with leased_at, learner)
        self.done = []
        self.encounters = {}     # variant -> EncounterTracker (aggregate, no per-step tracking)
        self._load()
        if not self.tasks and not self.running and not self.done:
            for r in range(rounds):
                for g in games:
                    for tier, share in (("executor", 1.0), ("tactician", 0.35), ("strategist", 0.15)):
                        self.add_task(dict(game=g, variant="base", tier=tier, steps=int(steps * share), mode="new",
                                           round=r))

    # ------------------------------------------------------------------ persistence
    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.tasks = d.get("tasks", []) + list(d.get("running", {}).values())   # running ones restart
            self.done = d.get("done", [])
        except (OSError, ValueError):
            pass

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"tasks": self.tasks, "running": self.running, "done": self.done[-500:]}, f, indent=1)
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ tasks
    def add_task(self, t):
        t = dict(t, id=t.get("id") or uuid.uuid4().hex[:10], queued=time.time())
        # retrain tasks jump the queue; a duplicate (same game/variant/tier/mode/focus) is not queued twice
        sig = (t["game"], t.get("variant"), t["tier"], t.get("mode"), t.get("focus"))
        if any((x["game"], x.get("variant"), x["tier"], x.get("mode"), x.get("focus")) == sig for x in self.tasks):
            return None
        if t.get("mode") in ("adapt", "scratch"):
            # ahead of the normal curriculum, behind earlier retrain tasks (keeps executor -> tactician -> strategist)
            pos = 0
            while pos < len(self.tasks) and self.tasks[pos].get("mode") in ("adapt", "scratch"):
                pos += 1
            self.tasks.insert(pos, t)
        else:
            self.tasks.append(t)
        return t["id"]

    def next_task(self, learner):
        self._expire()
        if not self.tasks:
            return None
        t = self.tasks.pop(0)
        t.update(learner=learner, leased_at=time.time())
        self.running[t["id"]] = t
        return t

    def finish(self, task_id, ok, note=""):
        t = self.running.pop(task_id, None)
        if not t:
            return
        if ok:
            self.done.append(dict(t, finished=time.time(), note=note))
        else:
            t["failures"] = t.get("failures", 0) + 1
            if t["failures"] < 3:                       # bounded retries: a task cannot fail forever
                self.tasks.append(t)
            else:
                self.done.append(dict(t, finished=time.time(), note=f"gave up: {note}"))

    def _expire(self):
        now = time.time()
        for sid in [s for s, v in self.slots.items() if now - v["seen"] > SLOT_TTL]:
            self.log(f"[Coordinator] slot {sid} lost")
            self.slots.pop(sid)
        for tid in [t for t, v in self.running.items() if now - v.get("leased_at", now) > TASK_TTL]:
            self.log(f"[Coordinator] task {tid} expired; re-queued")
            self.tasks.append(self.running.pop(tid))

    # ------------------------------------------------------------------ slots
    def heartbeat(self, actor, host, slots):
        now = time.time()
        for s in slots:
            sid = f"{actor}:{s['slot']}"
            cur = self.slots.get(sid, {"leased_by": None})
            cur.update(host=host, port=s["port"], actor=actor, seen=now)
            self.slots[sid] = cur

    def lease(self, learner, n):
        self._expire()
        free = [sid for sid, v in self.slots.items() if v["leased_by"] in (None, learner)]
        got = free[:n]
        for sid in got:
            self.slots[sid]["leased_by"] = learner
        return [dict(id=sid, host=self.slots[sid]["host"], port=self.slots[sid]["port"]) for sid in got]

    def release(self, learner, ids=None):
        for sid, v in self.slots.items():
            if v["leased_by"] == learner and (ids is None or sid in ids):
                v["leased_by"] = None

    # ------------------------------------------------------------------ encounters (global 590/600 rule)
    def encounter(self, rec):
        variant = rec["key"].split("|")[0]
        game = rec.get("game", "")
        tr = self.encounters.get(variant)
        if tr is None:
            p = os.path.join(os.path.dirname(self.path), f"encounters_{variant}.json")
            tr = self.encounters[variant] = EncounterTracker(path=p, variant=variant, log=self.log)
        tr._record(rec["key"], rec["died"])
        for req in tr.pop_requests():
            if req["mode"] in ("adapt", "scratch"):
                for tier in ("executor", "tactician", "strategist"):
                    self.add_task(dict(game=game, variant=variant, tier=tier, steps=int(rec.get("retrain_steps", 200000)),
                                       mode=req["mode"], focus=req["monster"], reason=req))
            self.log(f"[Coordinator] retrain request {req}")
        tr.save()

    def status(self):
        return {"slots": {k: {kk: vv for kk, vv in v.items()} for k, v in self.slots.items()},
                "queued": self.tasks, "running": self.running, "done": len(self.done)}


def serve(host="0.0.0.0", port=8765, state_path="/shared/coordinator.json", games=("monsterlily",), steps=1_000_000,
          rounds=2, log=print):
    st = State(state_path, list(games), steps, rounds, log)
    token = os.environ.get("ROGUEBOT_TOKEN", "")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth(self):
            return not token or self.headers.get("X-Token") == token

        def do_GET(self):
            if not self._auth():
                return self._json(403, {"error": "token"})
            with st.lock:
                if self.path.startswith("/status"):
                    return self._json(200, st.status())
            self._json(404, {"error": "unknown"})

        def do_POST(self):
            if not self._auth():
                return self._json(403, {"error": "token"})
            n = int(self.headers.get("Content-Length", "0") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": "json"})
            with st.lock:
                p = self.path
                if p == "/heartbeat":
                    st.heartbeat(req["actor"], req["host"], req["slots"])
                    res = {"ok": True}
                elif p == "/task/next":
                    res = {"task": st.next_task(req["learner"])}
                elif p == "/task/done":
                    st.finish(req["id"], req.get("ok", True), req.get("note", ""))
                    res = {"ok": True}
                elif p == "/task/add":
                    res = {"id": st.add_task(req)}
                elif p == "/lease":
                    res = {"slots": st.lease(req["learner"], int(req["n"]))}
                elif p == "/release":
                    st.release(req["learner"], req.get("ids"))
                    res = {"ok": True}
                elif p == "/encounter":
                    for rec in req.get("records", [req]):
                        st.encounter(rec)
                    res = {"ok": True}
                else:
                    return self._json(404, {"error": "unknown"})
                st.save()
            self._json(200, res)

    srv = ThreadingHTTPServer((host, port), H)
    log(f"[Coordinator] listening on {host}:{port}; {len(st.tasks)} tasks queued")
    srv.serve_forever()


class Client:
    """Small JSON client with timeouts (used by actors and the learner)."""

    def __init__(self, url, timeout=15.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.token = os.environ.get("ROGUEBOT_TOKEN", "")

    def post(self, path, obj):
        import urllib.request
        req = urllib.request.Request(self.url + path, data=json.dumps(obj).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Token": self.token})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def get(self, path):
        import urllib.request
        req = urllib.request.Request(self.url + path, headers={"X-Token": self.token})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())
