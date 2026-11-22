"""Reconstruct the original static headphone stimuli and decode from waveforms."""

import warnings
import zipfile
from datetime import datetime
from io import BytesIO

import h5py
import numpy as np
from common import (
    DIRECTIONS,
    RATE,
    cart,
    evaluation_rows,
    filter_path,
    indices,
    rows,
    unit,
)
from fetch import BACKGROUND, read_logs
from scipy.fft import irfft, rfft
from scipy.io.wavfile import WavFileWarning, read
from scipy.signal import fftconvolve

NFFT = 4096
BINS = np.unique(np.round(np.geomspace(200, 16500, 96) * NFFT / RATE).astype(int))


def load_filters(head):
    with h5py.File(filter_path(head)) as f:
        assert f["Data.SamplingRate"][0] == 44100
        return f["Data.IR"][:][indices(f["SourcePosition"][:])].astype("float32")


def mono(z, filename):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        sr, x = read(BytesIO(z.read(f"48k/{filename[:2]}/{filename}")))
    assert sr == 48000 and x.ndim == 1
    x = x.astype(np.float32)
    x /= np.abs(x).max()
    n_out = round(len(x) * RATE / sr)
    y = np.interp(
        np.linspace(0, len(x) - 1, n_out, dtype=np.float32),
        np.arange(len(x), dtype=np.float32),
        x,
    ).astype(np.float32)
    n_fade = int(0.02 * RATE)
    y[:n_fade] *= np.arange(n_fade, dtype=np.float32) / n_fade
    return y


def render(source, hrir):
    gain = np.clip(1.0 / np.sqrt(np.sum(hrir * hrir) + 1e-12), 0.25, 4.0)
    stereo = fftconvolve(source[None], hrir, axes=-1) * gain
    length = int(np.ceil(len(source) / 512)) * 512
    output = stereo[:, :length]
    return np.pad(output, ((0, 0), (0, length - output.shape[1])))


def signature(spec):
    left, right = spec[..., 0, :, :], spec[..., 1, :, :]
    cross = (left * right.conj()).mean(axis=-2)
    pl = (abs(left) ** 2).mean(axis=-2)
    pr = (abs(right) ** 2).mean(axis=-2)
    den = np.maximum(pl + pr, 1e-20)
    return np.concatenate(
        [
            (2 * cross.real / den)[..., BINS],
            (2 * cross.imag / den)[..., BINS],
            ((pl - pr) / den)[..., BINS],
        ],
        axis=-1,
    )


def acoustic(stereo):
    blocks = np.lib.stride_tricks.sliding_window_view(stereo, NFFT, axis=-1)[
        :, :: NFFT // 2
    ]
    spec = rfft(blocks * np.hanning(NFFT).astype("float32"))
    cross = (spec[0] * spec[1].conj()).mean(0)
    phat = cross / (abs(cross) + 1e-20)
    phat[round(1.5e3 * NFFT / RATE) :] = 0
    corr = irfft(phat)
    tau = np.arange(-50, 51)
    # Negative cross-correlation lag means left channel earlier, i.e. a left source.
    itd = -tau[corr[tau].argmax()]
    ild = 10 * np.log10(np.sum(stereo[0] ** 2) / np.sum(stereo[1] ** 2))
    return signature(spec), itd, ild


def timing():
    record = {}
    previous = {}
    for r in read_logs():
        key = r["listener"], r["method"]
        index = int(r["trial_index"])
        stamp = datetime.fromisoformat(r["timestamp"])
        delta = (stamp - previous[key]).total_seconds() if index else np.nan
        previous[key] = stamp
        record[*key, index] = delta
    return record


def decode(d, output):
    elapsed = timing()
    heads = sorted({r["head"] for r in d})
    templates = {h: load_filters(h) for h in heads + BACKGROUND}
    signals = []
    durations = []
    with zipfile.ZipFile("48k.zip") as z:
        for r in d:
            src = mono(z, r["file"])
            stereo = render(src, templates[r["head"]][r["index"]])
            signals.append(acoustic(stereo))
            durations.append(len(src) / RATE)
    key = np.asarray([t[0] for t in signals])

    def dictionary(hs):
        v = signature(rfft(np.stack([templates[h] for h in hs])[..., None, :], n=NFFT))
        dic = np.reshape(v, (-1, len(key[0])))
        sim = unit(key) @ unit(dic).T
        best = sim.argmax(1) % 45
        neighbors = np.argsort(-sim, axis=1)[:, :5] % 45
        return DIRECTIONS[best], unit(DIRECTIONS[neighbors].mean(1))

    known, _ = dictionary(heads + BACKGROUND)
    novel, knn = dictionary(BACKGROUND)
    data = {
        k: np.asarray([r[k] for r in d])
        for k in ["voice", "sentence", "index", "head", "method"]
    }
    data["person"] = np.array([int(r["listener"][1:]) - 28 for r in d])
    data["position"] = np.asarray([int(r["trial_index"]) for r in d])
    data["elapsed"] = np.asarray(
        [elapsed[r["listener"], r["method"], int(r["trial_index"])] for r in d]
    )
    data["duration"] = durations
    data["human"] = cart(
        np.array([float(r["chosen_az"]) for r in d]),
        np.array([float(r["chosen_el"]) for r in d]),
    )
    data["dictionary"] = known
    data["unseen"] = novel
    data["neighbors"] = knn
    data["itd"] = np.array([t[1] for t in signals])
    data["ild"] = np.array([t[2] for t in signals])
    np.savez_compressed(output, **data)


def main():
    decode(rows(), "trials.npz")
    decode(evaluation_rows(), "evaluation.npz")


if __name__ == "__main__":
    main()
