"""Recreate anonymous per-window aggregates from locally downloaded Tufts recordings."""

import csv
import hashlib
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, rfft
from scipy.signal import butter, correlate, resample_poly, sosfilt
from scipy.special import logit

ROOT = Path(__file__).resolve().parent
SR = 48000
HOP = 480
# Offset in source samples, indexed by list and forward turn, of the 55
# prior pilot clips. Their full 3 s footprints are excluded.
PILOT = [
    [
        675840,
        280800,
        58560,
        1534560,
        485760,
        33600,
        1624800,
        462240,
        1503360,
        23040,
        466080,
        649920,
        927840,
        50880,
        397920,
        660000,
        383040,
        157920,
        701280,
        1388160,
        1132320,
        813600,
        809280,
        258240,
        665280,
        700320,
        173760,
        1116000,
    ],
    [
        1402080,
        45600,
        392640,
        535200,
        436320,
        218880,
        467040,
        185280,
        220320,
        221760,
        1097760,
        870720,
        370560,
        288000,
        776640,
        934560,
        885120,
        309120,
        873120,
        1466400,
        210240,
        515040,
        57120,
        3097920,
        203040,
        457440,
        651360,
    ],
]


def runs(bool_array):
    edges = np.diff(np.r_[False, bool_array, False].astype(int))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def boundaries(y, k):
    # Inserted digital silence surrounds each tone. Recordings contain
    # 1s of pre-beep silence and 2s before each natural turn begins.
    active = np.flatnonzero(y)
    g = np.flatnonzero(np.diff(active) > 0.95 * SR)
    beeps = active[g + 1][::2][:-1]
    starts = active[g + 1][1::2][:-1]
    ends = (active[g] + 1)[2::2]
    assert len(starts) == len(ends) == len(beeps) == 28 - k
    assert np.all((starts - beeps) / SR > 2)
    for i in beeps:
        tone = np.argmax(abs(rfft(y[i : i + 6240], n=48000)))
        assert 1950 <= tone <= 1970
    return beeps, starts, ends


def alignment(s, beeps, y):
    values = []
    for i in beeps:
        c = abs(
            correlate(
                y[i - 16800 : i + 23040], s[i : i + 6240], mode="valid", method="fft"
            )
        )
        t = int(c.argmax())
        values.append(((t - 16800) / 48, float(c[t] / max(np.median(c), 1.0e-9))))
    lag, ratio = np.array(values).T
    strong = ratio > 8
    center = np.median(lag[strong]) if strong.any() else 0
    good = strong & (abs(lag - center) <= 25)
    allowed = good.sum() >= math.ceil(len(beeps) * 0.70)
    # Constant shift estimated on odd-indexed usable anchors, audited on even.
    fit = good & (np.arange(len(beeps)) % 2 == 0)
    hold = good & ~fit
    delay = float(np.median(lag[fit])) if fit.any() else 0
    errs = (lag[hold] - delay).tolist()
    return bool(allowed), delay, errs


def rms10(x):
    return (np.mean(x[: len(x) // HOP * HOP].reshape(-1, HOP) ** 2, axis=1)) ** 0.5


def features(y):
    # 40 ms frames with 10 ms hop at 8 kHz; remove DC and low rumble.
    v = resample_poly(y, 1, 6)
    v = sosfilt(
        butter(2, [70, 3000], btype="bandpass", fs=8000, output="sos"), v
    ).astype(np.float32)
    blocks = np.lib.stride_tricks.sliding_window_view(v, 320)[::80]
    power = np.mean(blocks * blocks, axis=1)
    ac = irfft(abs(rfft(blocks, n=640)) ** 2, n=640)
    # Autocorrelation peaks with a 70-450 Hz period.
    peaks = (ac[:, 18:115] >= ac[:, 17:114]) & (ac[:, 18:115] > ac[:, 19:116])
    periodicity = np.where(peaks, ac[:, 18:115], 0).max(axis=1) / np.maximum(
        ac[:, 0], 1.0e-12
    )
    return np.sqrt(power), periodicity


def has_response(e, p, gate, strict, lead_ms=1000):
    intervals = runs(e > gate * (1.5 if strict else 1.0))
    merged = []
    for x, z in intervals:
        if merged and x - merged[-1][1] <= 12:
            merged[-1][1] = z
        else:
            merged.append([x, z])
    for x, z in merged:
        voiced = (p[x:z] > (0.46 if strict else 0.33)) & (e[x:z] > gate * 1.6)
        if z - x >= 9 and np.sum(voiced) >= (9 if strict else 5):
            # Stamp first energy rise 20 ms after the 40 ms frame starts.
            t = int(x) * 10 + 20 - lead_ms
            if 0 <= t < 500:
                return True
    return False


def select_windows(a, pilot):
    # Indices in 10 ms blocks from turn onset. Forecast at the end of each prefix.
    energy = rms10(a)
    windows = sliding_window_view(energy, 250)[:-50]
    q = np.quantile(windows, 0.9, axis=1)
    quiet = np.max(windows[:, -12:], axis=1) < 0.05 * q
    onset = windows[:, -13] >= 0.05 * q
    speech = np.max(windows[:, -37:-12], axis=1) > 0.25 * q
    last_end = 0
    for start in np.flatnonzero(quiet & onset & speech) * HOP:
        if start < last_end or abs(start - pilot) < 3 * SR:
            continue
        yield int(start)
        last_end = start + 3 * SR


def silero(x, session):
    batch = len(x)
    state = np.zeros((2, batch, 128), dtype="float32")
    x = np.pad(np.array(x), ((0, 0), (64, 0)))
    preds = []
    for t in range(0, 32768, 512):
        scores, state = session.run(
            None,
            {
                "input": x[:, t : t + 576],
                "state": state,
                "sr": np.array(16000, dtype="int64"),
            },
        )
        preds.append(scores.ravel())
    return np.array(preds).T


def vad_response(probs):
    # Common posterior threshold, require two consecutive 32 ms bins.
    iv = []
    for x, y in runs(probs >= 0.5):
        if iv and x - iv[-1][1] <= 3:
            iv[-1][1] = y
        else:
            iv.append([x, y])
    return any(y - x >= 2 and 1024 <= x * 32 < 1524 for x, y in iv)


def digest(x):
    return hashlib.sha256(x.tobytes()).digest()


def load_turns(work, role, group):
    raw, sr = sf.read(work / f"{role}_speech_{group}.wav", dtype="int32")
    assert sr == SR and raw.ndim == 1
    s = raw.astype(np.float32) / 2147483648
    beeps, starts, ends = boundaries(s, group)
    ids = [digest(raw[x:y]) for x, y in zip(starts, ends)]
    return s, beeps, starts, ends, ids


def collect_windows(speech, starts, ends, group):
    rows = []
    clips = []
    for turn, (a, b) in enumerate(zip(starts, ends)):
        for start in select_windows(speech[a:b], PILOT[group][turn]):
            # Only the 120,000 source samples before the forecast are retained.
            prefix = speech[a + start : a + start + 120000].copy()
            assert len(prefix) == 120000 and a + start + 144000 <= b
            rms = rms10(prefix)
            quiet = rms[-50:] < 0.05 * np.quantile(rms, 0.9)
            assert quiet[-12:].all() and not quiet[-13]
            rows.append(
                dict(
                    group=group,
                    turn=turn,
                    start_sample=start,
                    quiet_fraction=float(quiet.mean()),
                    train_n=0,
                    train_hits=0,
                    test_n=0,
                    test_hits=0,
                    strict_hits=0,
                    silero_hits=0,
                )
            )
            clips.append(prefix)
    return rows, clips


def add_listener_data(rows, bounds, source, beeps, paths, role, vad, pilot=None):
    cutoffs = [bounds[r["turn"]] + r["start_sample"] + 120000 for r in rows]
    residuals = []
    n = 0
    for path in paths:
        y, sr = sf.read(path, dtype="float32")
        assert sr == SR and y.ndim == 1
        ok, lag_ms, errs = alignment(source, beeps, y)
        if not ok:
            continue
        residuals.extend(errs)
        n += 1
        lags = round(lag_ms * 48)
        level = rms10(y)
        gate = max(float(np.median(level)) * 5, float(np.quantile(level, 0.995)) * 0.06)
        if pilot is not None:
            # Recreate just the pooled count in the original 55-window pilot,
            # using its original 4 s microphone windows separated from the inputs.
            for turn, start in enumerate(PILOT[pilot["group"]]):
                center = bounds[turn] + start + 120000 + lags
                e, p = features(y[center - 3 * SR : center + SR])
                pilot["hits"] += int(has_response(e, p, gate, False, lead_ms=3000))
                pilot["n"] += 1
        for first in range(0, len(rows), 16):
            chunk = rows[first : first + 16]
            inputs = []
            for j, row in enumerate(chunk):
                center = cutoffs[first + j] + lags
                e, p = features(y[center - SR : center + SR])
                row[f"{role}_n"] += 1
                row[f"{role}_hits"] += int(has_response(e, p, gate, False))
                if role == "test":
                    row["strict_hits"] += int(has_response(e, p, gate, True))
                    inputs.append(
                        resample_poly(y[center - 49152 : center + 49152], 1, 3)
                    )
            if inputs:
                for row, probs in zip(chunk, silero(inputs, vad)):
                    row["silero_hits"] += int(vad_response(probs))
    assert n >= 5
    return dict(
        eligible=len(paths),
        retained=n,
        checked_tones=len(residuals),
        median_abs_ms=float(np.median(np.abs(residuals))),
        p95_abs_ms=float(np.quantile(np.abs(residuals), 0.95)),
    )


def add_scores(work, all_rows, clips):
    import torch

    # Optional MaAI live-device imports are unused by batch inference.
    for driver in ("pyaudio", "pygame"):
        if importlib.util.find_spec(driver) is None:
            sys.modules[driver] = types.ModuleType(driver)
    from maai import MaaiBatch

    torch.manual_seed(0)
    torch.set_num_threads(2)
    m = MaaiBatch(
        mode="bc",
        lang="en",
        model_type="normal",
        frame_rate=20,
        cpc_model=str(work / "cpc.pt"),
        local_model=str(work / "bc.pt"),
        batch_size=4,
    )
    silence = np.zeros(40000, dtype=np.float32)
    predictions = m.process_many([(resample_poly(x, 1, 3), silence) for x in clips])
    assert len(predictions) == len(all_rows)
    for row, pred in zip(all_rows, predictions):
        assert np.array_equal(pred["end_sample"], np.arange(1, 51) * 800)
        score = np.asarray(pred["p_bc"], dtype=float)
        row["maai"] = round(float(score[-1]), 9)
        history = logit(np.clip(score[39:49], 1e-6, 1 - 1e-6))
        row["history_logit"] = round(float(np.mean(history)), 9)


def main(work):
    from fetch import verify

    verify(work)
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    vad = ort.InferenceSession(
        str(work / "silero"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    summary = {}
    all_rows = []
    pilot_counts = []
    clips = []
    seen = set()
    for group in range(2):
        print("extracting list", group, flush=True)
        source, beeps, starts, ends, ids = load_turns(work, "train", group)
        assert set(ids).isdisjoint(seen) and len(set(ids)) == len(ids)
        seen.update(ids)
        rows, prefixes = collect_windows(source, starts, ends, group)
        paths = sorted(work.glob(f"train_response_{group}_*.wav"))
        pilot = dict(group=group, hits=0, n=0)
        summary[f"train_{group}"] = add_listener_data(
            rows, starts, source, beeps, paths, "train", vad, pilot=pilot
        )
        pilot_counts.append(pilot)
        other, beeps, rs, re, _ = load_turns(work, "test", group)
        matched_starts = rs[::-1]
        worst = 0.0
        for a, b, c, d in zip(starts, ends, matched_starts, re[::-1]):
            assert b - a == d - c
            worst = max(worst, float(np.max(np.abs(source[a:b] - other[c:d]))))
        assert worst < 1 / 32768
        summary[f"max_source_difference_{group}"] = worst
        paths = sorted(work.glob(f"test_response_{group}_*.wav"))
        summary[f"test_{group}"] = add_listener_data(
            rows, matched_starts, other, beeps, paths, "test", vad
        )
        all_rows.extend(rows)
        clips.extend(prefixes)
    assert len({digest(x) for x in clips}) == len(clips)
    print("scoring", len(clips), "prefixes", flush=True)
    add_scores(work, all_rows, clips)
    for path, result in [("windows.csv", all_rows), ("pilot-counts.csv", pilot_counts)]:
        with (ROOT / path).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
