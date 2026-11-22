"""Static horizontal simulation from the exact named public 3DTI and headphone EQ files."""

import struct
import warnings
from functools import lru_cache

import h5py
import numpy as np
from scipy.io import loadmat, wavfile
from scipy.signal import fftconvolve

from fetch import FILTERS, experiment

GRID = sorted({(int(r["azi_target"]), int(r["ele_target"])) for r in experiment()})
assert len(GRID) == 33

FS = 48000
RECORD = np.dtype(
    [
        ("az", "<i4"),
        ("el", "<i4"),
        ("delay", "<u8", 2),
        ("nleft", "<u8"),
        ("left", "<f4", 256),
        ("nright", "<u8"),
        ("right", "<f4", 256),
    ]
)


@lru_cache(None)
def hrtf(name):
    path = FILTERS / name
    with path.open("rb") as f:
        assert struct.unpack("<BIIfQ", f.read(21)) == (1, FS, 256, 1.5, 793)
        data = np.frombuffer(f.read(), RECORD)
    assert (
        len(data) == 793
        and np.all(data["nleft"] == 256)
        and np.all(data["nright"] == 256)
    )
    lookup = {(int(t["az"]), int(t["el"])): t for t in data}
    with h5py.File(path.with_suffix(".sofa")) as f:
        assert np.array_equal(f["Data.SamplingRate"][...], [FS])
        assert np.array_equal(f["ListenerView"][...], [[1, 0, 0]])
        assert np.array_equal(f["ListenerUp"][...], [[0, 0, 1]])
        assert np.allclose(f["ReceiverPosition"][..., 0], [[0, 0.09, 0], [0, -0.09, 0]])
        assert f["SourcePosition"].attrs["Type"] == b"spherical"
        pos = f["SourcePosition"][...]
        permuted = np.array(
            [lookup[(round(az) % 360, round(el) % 360)] for az, el, _ in pos]
        )
        assert np.array_equal(f["Data.Delay"][...], permuted["delay"])
        ir = f["Data.IR"][...].astype("float32")
        for channel, k in enumerate(("left", "right")):
            assert np.array_equal(ir[:, channel], permuted[k])
    filters = {}
    for angle, elevation in GRID:
        t = lookup[(angle, elevation % 360)]
        # Constant output length across filters and directions. Delays are samples.
        h = np.zeros((2, 384))
        for channel, k in enumerate(("left", "right")):
            d = int(t["delay"][channel])
            h[channel, d : d + 256] = t[k]
        filters[angle, elevation] = h
    return filters


@lru_cache(None)
def headphone(name):
    path = FILTERS / name
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
        rate, data = wavfile.read(path)
    eq = loadmat(path.with_suffix(".mat"))
    assert rate == int(eq["fs"].item()) == FS
    assert data.shape == (2048,)
    assert np.array_equal(data, eq["eq_both"].ravel().astype("float32")) == (
        not name.startswith("P0250")
    )
    return {
        "named": data[None, :],
        "common": eq["eq_both"].T,
        "stereo": eq["eq"].T,
        "none": np.ones((1, 1)),
    }


@lru_cache(None)
def source(seed, gap_ms):
    bursts = np.random.default_rng(seed).normal(0, 0.05, (3, 4800)) * np.hanning(4800)
    gap = np.zeros(gap_ms * 48)
    return np.concatenate((bursts[0], gap, bursts[1], gap, bursts[2]))


def render(name, eq, angle, elevation=0, mode="named", seed=58, gap_ms=0):
    b = source(seed, gap_ms)
    h = hrtf(name)[angle, elevation]
    e = headphone(eq)[mode]
    combined = fftconvolve(h, e, axes=-1)
    return fftconvolve(combined, b[None, :], axes=-1).astype("float32").T


def features(wave):
    # Only the stereo samples enter this function. No source, IDs, direction, or response.
    x = wave.astype(float)
    ild = 10 * np.log10(np.sum(x[:, 0] ** 2) / np.sum(x[:, 1] ** 2))
    n = 1 << (len(x) - 1).bit_length()
    f = np.fft.rfftfreq(n, 1 / FS)
    y = np.fft.rfft(x, n=n, axis=0)
    # Right vs left: a positive lag means that the left leads.
    cross = y[:, 1] * y[:, 0].conj()
    cross[(f < 200) | (f > 1500)] = 0
    corr = np.fft.irfft(cross, n=n)
    lags = np.arange(-48, 49)
    itd = lags[np.argmax(corr[lags % n])] * 1e6 / FS
    # Optional spectral control; powers averaged in 24 log-spaced bands, 200 Hz to 16 kHz.
    idx = np.searchsorted(f, np.geomspace(200, 16000, 25))
    power = np.cumsum(np.abs(y) ** 2, axis=0)
    band = 10 * np.log10(
        np.maximum(np.diff(power[idx - 1], axis=0) / np.diff(idx)[:, None], 1e-16)
    )
    return np.r_[ild, itd, (band - band.mean()).ravel()]
