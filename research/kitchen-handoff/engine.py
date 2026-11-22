"""Replay the 2019 study with its Python MDP and TensorFlow.js policy weights."""

import json
import sys
import types
from pathlib import Path

import numpy as np

AGENTS = ("ppo_sp", "pbt", "ppo_bc")
MOVE = ((0, -1), (0, 1), (1, 0), (-1, 0), (0, 0), "interact")


def action(x):
    return x.lower() if isinstance(x, str) else tuple(x)


def object_key(name, state):
    # Browser soup keeps cooking after readiness. Policy inputs cap the clock at 20.
    return (name, (*state[:2], min(20, state[2])) if state else ())


def keydict(s):
    def obj(o):
        return object_key(o["name"], o.get("state")) if o else None

    people = tuple(
        (tuple(p["position"]), tuple(p["orientation"]), obj(p.get("held_object")))
        for p in s["players"]
    )
    items = tuple(sorted((tuple(v["position"]), obj(v)) for v in s["objects"].values()))
    return people, items


def key(s):
    def obj(o):
        return object_key(o.name, o.state) if o else None

    people = tuple((p.position, p.orientation, obj(p.held_object)) for p in s.players)
    items = tuple(sorted((pos, obj(v)) for pos, v in s.objects.items()))
    return people, items


def read_policy(directory):
    manifest = json.loads((directory / "model.json").read_text())["weightsManifest"][0]
    data = np.fromfile(directory / manifest["paths"][0], dtype="<f4")
    weights = {}
    pos = 0
    for field in manifest["weights"]:
        name = field["name"].split("/pi/")[-1]
        n = np.prod(field["shape"])
        weights[name] = data[pos : pos + n].reshape(field["shape"])
        pos += n
    assert pos == len(data)
    return weights


def infer(weights, observation):
    v = observation.astype(np.float32)
    for layer, padding in [("conv_initial", 2), ("conv_0", 1), ("conv_1", 0)]:
        w = weights[layer + "/kernel"]
        if padding:
            v = np.pad(v, ((padding, padding), (padding, padding), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(v, w.shape[:2], axis=(0, 1))
        patches = patches.transpose(0, 1, 3, 4, 2).reshape(*patches.shape[:2], -1)
        v = patches @ w.reshape(-1, w.shape[-1]) + weights[layer + "/bias"]
        v = np.maximum(v, 0.2 * v)
    v = v.reshape(-1)
    for layer in ("dense", "dense_1", "dense_2"):
        if layer + "/kernel" in weights:
            v = v @ weights[layer + "/kernel"] + weights[layer + "/bias"]
            v = np.maximum(v, 0.2 * v)
    return MOVE[(v @ weights["w"] + weights["b"]).argmax()]


class Kitchen:
    def __init__(self, cache, layout_name, grid):
        archives = Path(cache) / "original"
        source = next(archives.glob("overcooked_ai-*/overcooked_ai_py"))
        self.assets = source.parent / "overcooked_ai_js" / "assets"
        # Load the archived MDP directly. The package initializer registers a Gym
        # environment and would require the old optional Gym stack.
        pkg = types.ModuleType("overcooked_ai_py")
        pkg.__path__ = [str(source.resolve())]
        sys.modules.setdefault(pkg.__name__, pkg)
        from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedGridworld

        self.object_type = ObjectState
        self.game = OvercookedGridworld.from_grid(grid)
        assets = next(archives.glob("overcooked-hAI-exp-*/static/assets"))
        self.models = {
            name: read_policy(assets / f"{name}_{layout_name}_agent") for name in AGENTS
        }
        self.actions = {}

    def initial(self):
        return self.game.get_standard_start_state()

    def partner(self, state, agent, index):
        k = (key(state), index, agent)
        if k not in self.actions:
            obs = self.game.lossless_state_encoding(state)[index]
            # The Python encoder merges lists by object type, losing loose items
            # of a type held by a chef. The study's browser encodes every item.
            for (x, y), obj in state.objects.items():
                if self.game.terrain_mtx[y][x] == "P":
                    obs[x, y, 15:17] = obj.state[1], min(20, obj.state[2])
                else:
                    obs[x, y, {"onion": 19, "dish": 18, "soup": 17}[obj.name]] = 1
            self.actions[k] = infer(self.models[agent], obs)
        return self.actions[k]
