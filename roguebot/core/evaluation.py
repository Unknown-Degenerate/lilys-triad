"""Game-independent episode evaluation for stairs, depth, gear, and failure modes.

The tracker consumes the same Facts as the tiers. It keeps aggregate counters in memory and optionally
appends one JSONL record per episode, so an endless play/training loop does not retain every episode.
"""
import json
import os
import time
from collections import Counter, deque


class EvaluationTracker:
    def __init__(self, boss_floor=8, path=None, context=None, recent_size=20, decay_threshold=0.2):
        self.boss_floor = int(boss_floor)
        self.path = path
        self.context = dict(context or {})
        self.recent_size = max(2, int(recent_size))
        self.decay_threshold = float(decay_threshold)
        self.history = deque(maxlen=self.recent_size * 2)
        self.counts = Counter()
        self.deepest_total = 0
        self.last_record = None
        self._current = None
        self._disk_lines = 0
        self._sync_disk()

    @staticmethod
    def _lock(handle, exclusive=False):
        if os.name == "posix":
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)

    @staticmethod
    def _unlock(handle):
        if os.name == "posix":
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _append(self, record):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            self._lock(handle, exclusive=True)
            try:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
            finally:
                self._unlock(handle)

    def _sync_disk(self):
        """Count only newly appended records, including other worker processes."""
        if not self.path:
            return
        try:
            with open(self.path, encoding="utf-8") as handle:
                self._lock(handle)
                try:
                    lines = handle.readlines()
                finally:
                    self._unlock(handle)
        except FileNotFoundError:
            return
        if len(lines) < self._disk_lines:       # rotated/truncated file: rebuild the aggregate
            self.counts = Counter()
            self.deepest_total = 0
            self.history = deque(maxlen=self.recent_size * 2)
            self._disk_lines = 0
        for line in lines[self._disk_lines:]:
            if line.strip():
                record = json.loads(line)
                self._count(record)
                self.last_record = record
        self._disk_lines = len(lines)

    @staticmethod
    def _depth(facts):
        return int(getattr(facts, "depth", 1) or 1) if facts is not None else 1

    @staticmethod
    def _equipment(facts):
        if facts is None:
            return None
        equipment = getattr(facts, "equipment", None)
        return dict(equipment) if equipment is not None else None

    @staticmethod
    def _label(value):
        return str(getattr(value, "name", value))

    def start(self, facts):
        if self._current is not None:
            self.finish("reset")
        depth = self._depth(facts)
        equipment = self._equipment(facts)
        inventory = getattr(facts, "inv_count", None) if facts is not None else None
        inventory = int(inventory) if inventory is not None else None
        self._current = {
            "start_floor": depth,
            "deepest_floor": depth,
            "previous_floor": depth,
            "floors_completed": 0,
            "stairs_floors": set(),
            "steps": 0,
            "strategies": set(),
            "tactics": set(),
            "descent_preparation": [],
            "start_inv_count": inventory,
            "max_inv_count": inventory,
            "start_equipment": equipment,
            "equipment_tracked": equipment is not None,
            "equipped": False if equipment is not None else None,
        }
        self._observe(facts)

    @staticmethod
    def _preparation(current):
        looted = (current["start_inv_count"] is not None and current["max_inv_count"] is not None
                  and current["max_inv_count"] > current["start_inv_count"])
        equipped = current["equipped"]
        if not looted or equipped is False:
            return False
        if equipped is None:
            return None
        return True

    def _observe(self, facts):
        if facts is None or self._current is None:
            return
        current = self._current
        depth = self._depth(facts)
        if depth > current["previous_floor"]:
            crossed = depth - current["previous_floor"]
            preparation = self._preparation(current)
            current["descent_preparation"].extend([preparation] * crossed)
            current["floors_completed"] += crossed
            current["previous_floor"] = depth
        current["deepest_floor"] = max(current["deepest_floor"], depth)
        if getattr(facts, "stairs", None):
            current["stairs_floors"].add(depth)

        inventory = getattr(facts, "inv_count", None)
        if inventory is not None:
            inventory = int(inventory)
            if current["max_inv_count"] is None:
                current["start_inv_count"] = inventory
                current["max_inv_count"] = inventory
            else:
                current["max_inv_count"] = max(current["max_inv_count"], inventory)

        equipment = self._equipment(facts)
        if equipment is not None:
            if current["start_equipment"] is None:
                current["start_equipment"] = dict(equipment)
                current["equipped"] = False
            current["equipment_tracked"] = True
            baseline = current["start_equipment"]
            if any(value > baseline.get(key, 0) for key, value in equipment.items()):
                current["equipped"] = True

    def update(self, facts, strategy=None, tactic=None):
        if self._current is None:
            self.start(facts)
        if strategy is not None:
            self._current["strategies"].add(self._label(strategy))
        if tactic is not None:
            self._current["tactics"].add(self._label(tactic))
        self._current["steps"] += 1
        self._observe(facts)

    def finish(self, outcome):
        if self._current is None:
            return None
        current = self._current
        stairs_found = bool(current["stairs_floors"])
        floor_completed = current["floors_completed"] > 0
        looted = (current["start_inv_count"] is not None and current["max_inv_count"] is not None
                  and current["max_inv_count"] > current["start_inv_count"])
        equipped = current["equipped"]
        unprepared_death = False
        if outcome == "death" and floor_completed:
            if not looted or equipped is False:
                unprepared_death = True
            elif equipped is None:
                unprepared_death = None
        pathological = outcome in ("loop_restart", "stuck_screen")
        preparation = current["descent_preparation"]
        prepared_descents = sum(item is True for item in preparation)
        unprepared_descents = sum(item is False for item in preparation)
        if not preparation:
            prepared_descent = False
        elif any(item is None for item in preparation):
            prepared_descent = None
        else:
            prepared_descent = all(item is True for item in preparation)
        failures = []
        if not stairs_found:
            failures.append("no_stairs")
        elif not floor_completed and outcome != "victory":
            failures.append("stairs_not_taken")
        if unprepared_death is True:
            failures.append("unprepared_descent")
        if pathological:
            failures.append("pathological_loop")

        record = dict(self.context)
        record.update({
            "t": time.time(),
            "outcome": outcome,
            "steps": current["steps"],
            "start_floor": current["start_floor"],
            "deepest_floor": current["deepest_floor"],
            "floors_completed": current["floors_completed"],
            "floor_completed": floor_completed,
            "stairs_found": stairs_found,
            "stairs_floors": sorted(current["stairs_floors"]),
            "boss_reached": current["deepest_floor"] >= self.boss_floor,
            "looted": looted,
            "equipped": equipped,
            "unprepared_death": unprepared_death,
            "prepared_descent": prepared_descent,
            "prepared_descents": prepared_descents,
            "unprepared_descents": unprepared_descents,
            "pathological": pathological,
            "strategies": sorted(current["strategies"]),
            "tactics": sorted(current["tactics"]),
            "failures": failures,
        })
        self._current = None
        self.last_record = record
        if self.path:
            self._append(record)
            self._sync_disk()
        else:
            self._count(record)
        return record

    def _count(self, record):
        self.counts["episodes"] += 1
        self.counts["outcome:" + record["outcome"]] += 1
        for key in ("stairs_found", "floor_completed", "boss_reached", "looted", "equipped",
                    "unprepared_death", "prepared_descent", "pathological"):
            if record[key] is True:
                self.counts[key] += 1
        if record["equipped"] is not None:
            self.counts["equipment_tracked"] += 1
        self.counts["floors_completed"] += record["floors_completed"]
        if record["stairs_found"] and record["floor_completed"]:
            self.counts["stairs_descents"] += 1
        self.counts["prepared_descents"] += record["prepared_descents"]
        self.counts["unprepared_descents"] += record["unprepared_descents"]
        for prefix, labels in (("strategy", record["strategies"]), ("tactic", record["tactics"])):
            for label in labels:
                self.counts[f"{prefix}:{label}:episodes"] += 1
                if record["floor_completed"]:
                    self.counts[f"{prefix}:{label}:floor_completed"] += 1
                if record["boss_reached"]:
                    self.counts[f"{prefix}:{label}:boss_reached"] += 1
        for reason in record["failures"]:
            self.counts["failure:" + reason] += 1
        self.deepest_total += record["deepest_floor"]
        self.history.append(record)

    def summary(self):
        self._sync_disk()
        episodes = self.counts["episodes"]

        def rate(key):
            return self.counts[key] / episodes if episodes else 0.0

        def window_rate(rows, key):
            return sum(row[key] is True for row in rows) / len(rows) if rows else 0.0

        def window_prepared_rate(rows):
            descents = sum(row["floors_completed"] for row in rows)
            prepared = sum(row["prepared_descents"] for row in rows)
            return prepared / descents if descents else 0.0

        def tier_rates(prefix):
            labels = sorted({key.split(":", 2)[1] for key in self.counts if key.startswith(prefix + ":")})
            result = {}
            for label in labels:
                count = self.counts[f"{prefix}:{label}:episodes"]
                result[label] = {
                    "episodes": count,
                    "floor_completion_rate": self.counts[f"{prefix}:{label}:floor_completed"] / count if count else 0.0,
                    "boss_reached_rate": self.counts[f"{prefix}:{label}:boss_reached"] / count if count else 0.0,
                }
            return result

        stairs = self.counts["stairs_found"]
        equipped = self.counts["equipped"]
        tracked = self.counts["equipment_tracked"]
        outcomes = {key.split(":", 1)[1]: value for key, value in sorted(self.counts.items())
                    if key.startswith("outcome:")}
        failures = {key.split(":", 1)[1]: value for key, value in sorted(self.counts.items())
                    if key.startswith("failure:")}
        history = list(self.history)
        recent = history[-self.recent_size:]
        previous = history[-2 * self.recent_size:-self.recent_size] if len(history) >= 2 * self.recent_size else []
        recent_floor = window_rate(recent, "floor_completed")
        previous_floor = window_rate(previous, "floor_completed")
        recent_boss = window_rate(recent, "boss_reached")
        previous_boss = window_rate(previous, "boss_reached")
        enough_history = len(recent) >= self.recent_size and len(previous) >= self.recent_size
        decay_detected = enough_history and (
            previous_floor - recent_floor >= self.decay_threshold
            or previous_boss - recent_boss >= self.decay_threshold
        )
        return {
            "episodes": episodes,
            "outcomes": outcomes,
            "failures": failures,
            "stairs_found": stairs,
            "stairs_found_rate": rate("stairs_found"),
            "floor_completed": self.counts["floor_completed"],
            "floor_completion_rate": rate("floor_completed"),
            "stairs_to_descent_rate": self.counts["stairs_descents"] / stairs if stairs else 0.0,
            "boss_floor": self.boss_floor,
            "boss_reached": self.counts["boss_reached"],
            "boss_reached_rate": rate("boss_reached"),
            "looted_rate": rate("looted"),
            "equipped_rate": equipped / tracked if tracked else 0.0,
            "unprepared_deaths": self.counts["unprepared_death"],
            "unprepared_death_rate": rate("unprepared_death"),
            "prepared_descents": self.counts["prepared_descents"],
            "unprepared_descents": self.counts["unprepared_descents"],
            "prepared_descent_rate": (self.counts["prepared_descents"] / self.counts["floors_completed"]
                                      if self.counts["floors_completed"] else 0.0),
            "pathological": self.counts["pathological"],
            "pathological_rate": rate("pathological"),
            "avg_deepest_floor": self.deepest_total / episodes if episodes else 0.0,
            "strategies": tier_rates("strategy"),
            "tactics": tier_rates("tactic"),
            "recent_episodes": len(recent),
            "recent_floor_completion_rate": recent_floor,
            "recent_boss_reached_rate": recent_boss,
            "recent_prepared_descent_rate": window_prepared_rate(recent),
            "recent_pathological_rate": window_rate(recent, "pathological"),
            "decay": {
                "detected": decay_detected,
                "floor_completion_drop": previous_floor - recent_floor,
                "boss_reached_drop": previous_boss - recent_boss,
                "previous_episodes": len(previous),
                "threshold": self.decay_threshold,
            },
        }
