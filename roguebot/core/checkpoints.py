"""Paired SB3 policy and reward-normalization checkpoints. Load trusted files only."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(path):
    path = Path(path).with_suffix(".zip")
    return (
        path,
        path.with_name(path.stem + "_vecnormalize.pkl"),
        path.with_suffix(".json"),
    )


def save_pair(path, model, env, **metadata):
    """Stage all writes first. Retain one previous generation on replacement."""
    policy, stats, meta = _files(path)
    policy.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=policy.parent) as scratch:
        directory = Path(scratch)
        model.save(str(directory / policy.name))
        env.save(str(directory / stats.name))
        record = dict(
            metadata,
            algo=type(model).__name__,
            num_timesteps=int(model.num_timesteps),
            saved=time.time(),
            policy_sha256=_digest(directory / policy.name),
            normalization_sha256=_digest(directory / stats.name),
        )
        (directory / meta.name).write_text(json.dumps(record, indent=2) + "\n")
        if policy.exists():
            previous = policy.parent / "previous"
            previous.mkdir(exist_ok=True)
            for item in (policy, stats, meta):
                if item.exists():
                    shutil.copyfile(item, directory / "backup")
                    os.replace(directory / "backup", previous / item.name)
                else:
                    (previous / item.name).unlink(missing_ok=True)
        # Install the hashes first. A reader encountering a mixed pair fails closed.
        for item in (meta, stats, policy):
            os.replace(directory / item.name, item)


def restore_pair(path, raw_env, stage, tb=None, **expected):
    """Read a final pair or a legacy SB3 numbered checkpoint. Never fall back to new weights."""
    from stable_baselines3.common.vec_env import VecNormalize

    policy, stats, meta = _files(path)
    numbered = re.fullmatch(r"(.+)_(\d+)_steps", policy.stem)
    if numbered and not meta.exists() and not stats.exists():
        prefix, step = numbered.groups()
        stats = policy.with_name(f"{prefix}_vecnormalize_{step}_steps.pkl")
        meta = policy.with_name(prefix + "_final.json")
    if not policy.is_file() or not stats.is_file():
        raise FileNotFoundError(f"Resume requires both {policy} and {stats}")
    record = json.loads(meta.read_text()) if meta.exists() else {}
    label = record.get("stage") or record.get("tier")
    if (label and label != stage) or (not label and policy.stem.split("_")[0] != stage):
        raise ValueError(f"Expected a {stage} checkpoint, got {policy.name}")
    for key, value in expected.items():
        if key in record and record[key] != value:
            raise ValueError(f"Checkpoint {key} mismatch for {policy}")
    for key, item in (("policy_sha256", policy), ("normalization_sha256", stats)):
        # Legacy SB3 checkpoints can share the metadata of a different final file.
        if (
            meta == policy.with_suffix(".json")
            and key in record
            and _digest(item) != record[key]
        ):
            raise ValueError(f"Checkpoint checksum mismatch for {item}")
    env = VecNormalize.load(str(stats), raw_env)
    if (
        env.action_space != raw_env.action_space
        or env.observation_space != raw_env.observation_space
    ):
        raise ValueError("Checkpoint spaces do not match the environment")
    if env.norm_obs or not env.norm_reward:
        raise ValueError("Expected reward-only VecNormalize statistics")
    env.training = True
    algo = record.get(
        "algo", "PPO" if stage in ("manager", "strategist") else "RecurrentPPO"
    )
    if stage in ("executor", "tactician") and algo != "RecurrentPPO":
        raise ValueError(f"Expected recurrent policy for {stage}")
    if stage in ("manager", "strategist") and algo != "PPO":
        raise ValueError(f"Expected PPO for {stage}")
    if algo == "RecurrentPPO":
        from sb3_contrib import RecurrentPPO as Algo
    elif algo == "PPO":
        from stable_baselines3 import PPO as Algo
    else:
        raise ValueError(f"Unsupported algorithm {algo}")
    model = Algo.load(str(policy), env=env, device="cpu", tensorboard_log=tb)
    steps = int(numbered[2]) if numbered else record.get("num_timesteps")
    if steps is not None and steps != model.num_timesteps:
        raise ValueError("Policy and checkpoint step counts differ")
    return model, env


def training_callback(directory, name, frequency, **metadata):
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingCallback(BaseCallback):
        def _on_step(self):
            for info in self.locals.get("infos", ()):
                for field in ("goal_reached", "low_steps", "tactic_reached"):
                    if field in info:
                        self.logger.record_mean(
                            "hierarchy/" + field, float(info[field])
                        )
                counts = info.get("input_counts")
                if counts:
                    # Aggregate over low-level requests, including all actions inside each goal.
                    for status, count in counts.items():
                        self.counts[status] += count
                if "outcome" in info and info["outcome"]:
                    self.outcomes[info["outcome"]] += 1
            if self.n_calls % self.frequency == 0:
                save_pair(
                    Path(directory) / f"{name}_{self.num_timesteps}_steps.zip",
                    self.model,
                    self.model.get_vec_normalize_env(),
                    **metadata,
                )
            return True

        def _on_rollout_start(self):
            self.counts = Counter()
            self.outcomes = Counter()

        def _on_rollout_end(self):
            total = sum(self.counts.values())
            if total:
                for status in ("executed", "partial", "failed", "skipped"):
                    self.logger.record("input/" + status, self.counts[status] / total)
            for outcome, count in self.outcomes.items():
                self.logger.record("episodes/" + str(outcome), count)

    callback = TrainingCallback()
    callback.frequency = max(1, frequency)
    return callback
