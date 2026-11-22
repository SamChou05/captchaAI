"""Reconstruct Rohe et al.'s unisensory stimulus conditions and score trials."""

import csv
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat, wavfile

RATE = 16000
PROMPT = (
    "How many beeps did you hear? Count the distinct beeps. "
    "Reply with a single digit from 1 to 4."
)


def tone_sequence(number, spacing, length):
    wave = np.zeros(round(length * RATE), dtype=np.float32)
    t = np.arange(round(0.027 * RATE)) / RATE
    envelope = np.minimum(1, np.minimum(t / 0.010, (0.027 - t) / 0.010))
    pulse = 0.5 * np.sin(2 * np.pi * 2000 * t) * envelope
    for i in range(number):
        start = round(i * spacing * RATE)
        wave[start : start + len(t)] = pulse
    return wave


def count_onsets(wave):
    width = round(0.005 * RATE)
    energy = np.convolve(wave**2, np.ones(width) / width, mode="same")
    audible = energy > 0.1 * energy.max()
    return int(np.count_nonzero(np.diff(audible.astype(int), prepend=0) == 1))


def generate():
    folder = Path("wav/beeps")
    folder.mkdir(parents=True, exist_ok=True)
    with open("beeps.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["wavname", "text", "version", "n", "onsets"])
        for version, spacing, length in [
            ("original", 1 / 15, 0.750),
            ("padded", 1 / 15, 1.5),
            ("slow", 0.3, 1.5),
        ]:
            for number in range(1, 5):
                wave = tone_sequence(number, spacing, length)
                name = f"/beeps/{version}{number}.wav"
                wavfile.write("wav" + name, RATE, wave)
                writer.writerow([name, PROMPT, version, number, count_onsets(wave)])


def analyze():
    digest = hashlib.sha256(Path("behavior.zip").read_bytes()).hexdigest()
    assert digest == "459dd2298f676123617e370cd9ac05f134cae091e8600aa5b19a85a726fcab32"
    with ZipFile("behavior.zip") as z:
        src = BytesIO(z.read("Behavioral data/BehavioralData.mat"))
        frame = pd.DataFrame(loadmat(src, simplify_cells=True)["BehavioralDat"])
    x = (
        frame[frame.modality == 2]
        .sort_values(["subject", "run", "runTrialNumber"])
        .copy()
    )
    assert (
        x.groupby(["subject", "nA"]).size().eq(40).all()
        and len(x) == 3680
        and x.task.eq(1).all()
    )
    x["correct"] = x.countingReport == x.nA
    valid = x.countingReport.notna()
    x["rt"] = x.countingReportRT.where(valid)
    assert x.loc[valid, "rt"].between(0, 4).all()

    def stats(items):
        return {
            "n": len(items),
            "missing": int(items.countingReport.isna().sum()),
            "correct": int(items.correct.sum()),
            "median_response_s": items.rt.median(),
            "responded_under_750ms": int((items.rt < 0.75).sum()),
            "correct_under_3s": int(((items.rt < 3) & items.correct).sum()),
        }

    means = x.groupby("subject").correct.mean().to_numpy()
    draws = np.random.default_rng(1234).choice(means, size=(10000, len(means)))
    report = {
        "all": stats(x),
        "accuracy_ci": np.quantile(draws.mean(1), [0.025, 0.975]).tolist(),
        "first": stats(x.groupby("subject").head(1)),
        "first_by_count": stats(x.groupby(["subject", "nA"]).head(1)),
        "by_count": {int(k): stats(v) for k, v in x.groupby("nA")},
    }
    responses = pd.crosstab(x.nA, x.countingReport.fillna(0))
    report["answers_0_missing_to_4"] = responses.to_numpy().tolist()
    q = pd.read_json("beeps-qwen.jsonl", lines=True).merge(
        pd.read_csv("beeps.csv"), on="wavname", validate="one_to_one"
    )
    assert len(q) == 12
    report["models"] = {}
    for version, rows in q.groupby("version"):
        rows = rows.sort_values("n")
        choices = np.array(rows.probabilities.tolist()).argmax(axis=1) + 1
        report["models"][version] = {
            "qwen": choices.tolist(),
            "onsets": rows.onsets.tolist(),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        generate()
    elif sys.argv[1] == "analyze":
        analyze()
    else:
        raise ValueError(sys.argv[1])
