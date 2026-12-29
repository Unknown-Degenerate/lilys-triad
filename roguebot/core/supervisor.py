"""The endless play cycle.

    loop forever (or --episodes N):
        start the game (bounded retries with back-off; a game that will not start never blocks the loop)
        play until the episode ends:   death      -> "death" sound, start again
                                       victory    -> victory chime, leave the victory screen up for 15 s, start again
                                       truncated  -> (time limit, stuck screen, loop-guard restart) start again
        every step: loop guard (anti endless loop), encounter statistics, watchdog heartbeat
        after the episode: retrain requests (590/600 rule) are handed to on_retrain (trainer / coordinator)

A watchdog thread kills the game when one step hangs longer than HANG_S (default 180 s); the blocked call then
fails and the cycle continues with a fresh game.
"""
import json
import os
import threading
import time
import traceback

from .loop_guard import LoopGuard
from .evaluation import EvaluationTracker
from roguebot.games.base import GameStartupError


class Watchdog:
    def __init__(self, timeout, on_hang, log=print):
        self.timeout, self.on_hang, self.log = timeout, on_hang, log
        self.beat = time.time()
        self.armed = False
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def heartbeat(self):
        self.beat = time.time()

    def _run(self):
        while not self._stop.wait(5.0):
            if self.armed and time.time() - self.beat > self.timeout:
                self.log(f"[Watchdog] no progress for {time.time() - self.beat:.0f}s: stopping the game")
                self.beat = time.time()
                try:
                    self.on_hang()
                except Exception as exc:
                    self.log(f"[Watchdog] stop failed: {exc}")

    def stop(self):
        self._stop.set()


class Supervisor:
    def __init__(self, make_env, agent, sounds=None, encounters=None, victory_pause=15.0, log=print,
                 max_steps=None, stats_path=None, on_retrain=None, hang_s=None, evaluation=None,
                 boss_floor=8, evaluation_path=None, evaluation_context=None):
        self.make_env, self.agent, self.sounds, self.enc, self.log = make_env, agent, sounds, encounters, log
        self.evaluation = evaluation or EvaluationTracker(boss_floor=boss_floor, path=evaluation_path,
                                                          context=evaluation_context)
        self.last_evaluation = None
        self.victory_pause = victory_pause
        self.max_steps = max_steps or int(os.environ.get("MAX_EPISODE_STEPS", "30000"))
        self.stats_path, self.on_retrain = stats_path, on_retrain
        self.guard = LoopGuard(log=log)
        self.env = None
        self.stop_flag = threading.Event()
        self.stats = {"episodes": 0, "deaths": 0, "victories": 0, "truncated": 0, "errors": 0, "best_depth": 0}
        self.watchdog = Watchdog(hang_s or float(os.environ.get("HANG_S", "180")), self._kill_game, log)

    def _kill_game(self):
        self.guard.report_hang()
        env = self.env
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    def _sound(self, ev):
        if self.sounds is not None:
            self.sounds.play(ev)

    @staticmethod
    def _progress_key(env, info):
        """(depth, level, known cells, items carried). HP is deliberately not progress: resting up and getting
        hurt again forever is exactly the kind of loop the guard has to catch."""
        f = env.facts() if hasattr(env, "facts") else None
        if f is None:
            return (info.get("depth") or 0, 0, 0, 0)
        cells = getattr(env, "progress_cells", None)
        return (f.depth, f.level, cells if cells is not None else len(f.passable), f.inv_count)

    @staticmethod
    def _improved(new, best):
        return new[0] > best[0] or new[1] > best[1] or (new[0] == best[0] and new[2] > best[2]) or new[3] != best[3]

    def _save_stats(self):
        if self.stats_path:
            tmp = self.stats_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.stats, fh, indent=1)
            os.replace(tmp, self.stats_path)

    def play_episode(self):
        """One game from start to end. -> outcome string."""
        env = self.env
        obs, info = env.reset()
        self.evaluation.start(env.facts() if hasattr(env, "facts") else None)
        self.agent.reset()
        self.guard.reset()
        self._sound("start")
        best = self._progress_key(env, info)
        outcome, steps = "time_limit", 0
        for steps in range(1, self.max_steps + 1):
            if self.stop_flag.is_set():
                self.last_evaluation = self.evaluation.finish("stopped")
                return "stopped"
            self.watchdog.heartbeat()
            action = self.agent.act(obs, env)
            obs, r, term, trunc, info = env.step(action)
            f = env.facts() if hasattr(env, "facts") else None
            self.evaluation.update(f, strategy=getattr(self.agent, "strategy", None),
                                   tactic=getattr(self.agent, "tactic", None))
            if self.enc is not None:
                self.enc.update(f)
            key = self._progress_key(env, info)
            improved = self._improved(key, best)
            if improved:
                if key[0] > best[0]:
                    self._sound("descend")
                if key[1] > best[1]:
                    self._sound("levelup")
                best = (max(key[0], best[0]), max(key[1], best[1]), key[2], key[3])
            sig = ((getattr(f, "screen_type", None), getattr(f, "screen_hash", None),
                    f.player, len(f.passable), f.hp) if f is not None else info.get("status"))
            sig = str((sig, info.get("changed")))
            instr = self.guard.step(sig, int(action), improved)
            if term or trunc:
                # A real death/victory/timeout wins over a simultaneous loop instruction.
                outcome = info.get("outcome") or ("death" if term else "time_limit")
                break
            if instr and instr[0] == "restart":
                self._sound("stuck")
                outcome = "loop_restart"
                break
            self.agent.instruct(instr)
        self.last_evaluation = self.evaluation.finish(outcome)
        self.stats["best_depth"] = max(self.stats["best_depth"], best[0] or 0)
        self.log(f"[Supervisor] episode {self.stats['episodes'] + 1}: {outcome} after {steps} steps, depth {best[0]}")
        if self.last_evaluation:
            self.log(f"[Evaluation] stairs={self.last_evaluation['stairs_found']} "
                     f"floor_completed={self.last_evaluation['floor_completed']} "
                     f"boss_reached={self.last_evaluation['boss_reached']} "
                     f"unprepared_death={self.last_evaluation['unprepared_death']}")
        return outcome

    def run(self, episodes=None):
        """Endless when episodes is None."""
        fails = 0
        self.watchdog.armed = True
        try:
            while not self.stop_flag.is_set() and (episodes is None or self.stats["episodes"] < episodes):
                try:
                    if self.env is None:
                        self.env = self.make_env()
                    outcome = self.play_episode()
                    fails = 0
                except GameStartupError:
                    self.evaluation.finish("error")
                    self.stats["errors"] += 1
                    raise
                except Exception as exc:
                    self.evaluation.finish("error")
                    self.stats["errors"] += 1
                    fails += 1
                    self.log(f"[Supervisor] error: {exc}\n{traceback.format_exc(limit=4)}")
                    try:
                        if self.env is not None:
                            self.env.close()
                    except Exception:
                        pass
                    self.env = None
                    wait = min(300.0, 5.0 * 2 ** min(fails - 1, 6))
                    self.log(f"[Supervisor] retrying in {wait:.0f}s (failure {fails} in a row)")
                    if self.stop_flag.wait(wait):
                        break
                    continue
                self.stats["episodes"] += 1
                if outcome == "victory":
                    self.stats["victories"] += 1
                    self._sound("victory")
                    self.log(f"[Supervisor] VICTORY - staying on the victory screen for {self.victory_pause:.0f}s")
                    self.watchdog.heartbeat()
                    self.stop_flag.wait(self.victory_pause)
                elif outcome == "death":
                    self.stats["deaths"] += 1
                    self._sound("death")
                else:
                    self.stats["truncated"] += 1
                if self.enc is not None:
                    self.enc.on_episode_end(outcome)
                    for req in self.enc.pop_requests():
                        self._sound("retrain")
                        if self.on_retrain:
                            self.on_retrain(req)
                self.stats["evaluation"] = self.evaluation.summary()
                self._save_stats()
        finally:
            self.watchdog.armed = False
            self.watchdog.stop()
            if self.env is not None:
                try:
                    self.env.close()
                except Exception:
                    pass
        return self.stats
