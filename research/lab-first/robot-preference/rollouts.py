"""Evaluate each fitted actor in the actual PickPlaceCan simulator on matched resets."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import OBS, create


def vector(obs):
    return np.concatenate(
        [obs["object-state"] if k == "object" else obs[k] for k in OBS]
    ).astype(np.float32)


def action(w, obs):
    x = (vector(obs) - w["mean"]) / w["std"]
    for name in ("0", "2", "4"):
        x = w[name + ".weight"] @ x + w[name + ".bias"]
        if name != "4":
            x = np.maximum(x, 0.0)
    return np.tanh(x)


def rollout(env, actor, seed):
    np.random.seed(seed)
    obs = env.reset()
    fingerprint = hashlib.sha256(vector(obs).tobytes()).hexdigest()[:16]
    for step in range(300):
        u = action(actor, obs)
        obs, reward, _, _ = env.step(u)
        if reward > 0.99:
            assert env._check_success()
            return {
                "seed": seed,
                "initial": fingerprint,
                "success": True,
                "steps": step + 1,
            }
    return {"seed": seed, "initial": fingerprint, "success": False, "steps": 300}


def run(jobs):
    env = create()
    env.reward_shaping = False
    folder = Path("rollouts")
    folder.mkdir(exist_ok=True)
    for job in jobs:
        name = job.replace(":", "_")
        source = Path("trained") / (name + ".npz")
        start = time.monotonic()
        with np.load(source) as f:
            actor = dict(f)
        dest = folder / (name + ".jsonl")
        existing = (
            list(map(json.loads, dest.read_text().splitlines()))
            if dest.exists()
            else []
        )
        done = {r["seed"] for r in existing}
        with dest.open("a") as out:
            for i in range(24):
                seed = 420001 + i
                if seed not in done:
                    result = rollout(env, actor, seed)
                    existing.append(result)
                    print(json.dumps(result), file=out, flush=True)
        print(
            name,
            len(existing),
            sum(r["success"] for r in existing),
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1:])
