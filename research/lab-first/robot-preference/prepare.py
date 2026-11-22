"""Prepare simulator observations for reproducing the frozen policy experiment."""

import hashlib
from pathlib import Path

import h5py
import numpy as np

OBS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
EVIDENCE = Path(__file__).with_name("evidence.npz")
DIGESTS = {
    "mh": "1cd1f6a23dd50fc057e3c65bcf710f402a22896a814047e04c3fdbb8f0dfd71f",
    "ph": "2e90c44517dfda237875d61ba52e38c1c6ac5a23a89c9acf8c86cbc3f4c79a5d",
}


def create():
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    return suite.make(
        "PickPlaceCan",
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        hard_reset=False,
        reward_shaping=True,
        ignore_done=True,
    )


def read(split):
    path = Path(f"can_{split}.hdf5")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGESTS[split]
    with h5py.File(path) as source:
        return {
            key: {
                "obs": np.concatenate([d["obs"][k][:] for k in OBS], axis=-1).astype(
                    "float32"
                ),
                "actions": d["actions"][:].astype("float32"),
                "rewards": d["rewards"][:],
                "states": d["states"][:],
            }
            for key, d in source["data"].items()
        }


def dense(env, states):
    result = []
    for state in states:
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        success = float(env._check_success())
        result.append(max(success, *env.staged_rewards()))
    return np.array(result, dtype="float32")


def main():
    raw = {"ph": read("ph"), "mh": read("mh")}
    with np.load(EVIDENCE) as f:
        meta = dict(f)
    demonstrations = [raw["mh"][k] for k in meta["offline_train_demos"]]

    def stack(name):
        return np.concatenate([d[name] for d in demonstrations])

    obs = stack("obs")
    terminal = np.zeros(len(obs), np.float32)
    terminal[np.cumsum([len(d["obs"]) for d in demonstrations]) - 1] = 1
    env = create()
    values = dense(env, stack("states"))
    env.close()
    # At a terminal transition the bootstrap multiplier is zero.
    out = {
        "obs": obs,
        "next": np.roll(obs, -1, axis=0),
        "done": terminal,
        "sparse": stack("rewards"),
        "dense": values,
        "actions": stack("actions"),
    }
    paired = []
    for split, ends, starts, length in zip(
        *(meta[k] for k in ("split", "demos", "start", "length")), strict=True
    ):
        points = np.arange(0, length, 5)
        offsets = points[np.linspace(0, len(points) - 1, 20).round().astype(int)]
        pair = []
        for key, start in zip(ends, starts, strict=True):
            demo = raw[split][key]
            pair.append(
                np.column_stack(
                    [demo["obs"][start + offsets], demo["actions"][start + offsets]]
                )
            )
        paired.append(pair)
    out.update(pairs=np.array(paired), ids=meta["id"])
    assert len(obs) == 42165 and len(paired) == 288
    np.savez_compressed("policy_data.npz", **out)


if __name__ == "__main__":
    main()
