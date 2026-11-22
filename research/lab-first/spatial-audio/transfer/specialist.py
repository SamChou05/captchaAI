"""Simulate population pointing distributions with the published Bayesian Listener 0.3.0."""

import h5py
import numpy as np
from bayesian_listener import BayesianListener
from common import RATE, evaluation_rows, filter_path, indices, rows, unit
from fetch import BACKGROUND


def main():
    heads = sorted({r["head"] for r in rows() + evaluation_rows()})
    assert not set(heads) & set(BACKGROUND)
    targets = []
    for head in heads:
        path = filter_path(head)
        listener = BayesianListener(path)
        # The source app feeds original HRIR samples to the output device
        # at its negotiated rate. Simulate the resulting physical time scale.
        listener.fs = RATE
        listener.compute_target(use_cache=False)
        with h5py.File(path) as f:
            ix = indices(f["SourcePosition"][:])
        targets.append(listener.target[ix])
    draws = []
    for ref in BACKGROUND:
        model = BayesianListener(filter_path(ref))
        model.compute_target()
        model.template = model.target
        points = []
        for tr in targets:
            model.target = tr
            posterior = model.infer(repetitions=24, seed=1305 + ref)
            response = model.estimate(posterior, seed=5902 + ref)
            points.append(unit(response.cartesian))
        draws.append(points)
        print(ref, flush=True)
    v = np.concatenate([np.asarray(h) for h in draws], axis=2).astype("float32")
    assert v.shape == (len(heads), 45, len(BACKGROUND) * 24, 3)
    np.savez_compressed("specialist.npz", heads=heads, points=v)


if __name__ == "__main__":
    main()
