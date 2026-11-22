"""Reconstruct archived responder judgments and the benign PHASE split."""

import ast
import hashlib
import json
import pickle
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SG = Path("sg")
HUMAN = SG / "PHASE/Human_Experiment_Files"
OUTPUTS = SG / "Outputs/Predictions"
TYPES = ["friendly", "neutral", "adversarial"]
CATCH = {
    "D082120_2101060": "adversarial",
    "D081920_1135270": "friendly",
    "D082920_2343080": "neutral",
    "D082320_13360100": "adversarial",
    "D083020_06230200": "friendly",
    "D082520_08100400": "neutral",
}


def key(path):
    # The test clips underwent coordinate flips. Base identifiers + environment identify the scene.
    return re.match(r"(.*?_E\d+)", Path(path).name)[1]


def simple(split):
    name = "SIMPLE_predicted_labels_" + (
        "train_partial" if split == "train" else "test"
    )
    lines = (OUTPUTS / name).read_text().split("episode_id: ")[1:]
    out = {}
    for block in lines:
        vals = block.splitlines()
        k = key(vals[1])
        if split == "train":
            k = Path(vals[1]).name.split("_prob_")[0] + ".mp4"
        assert k not in out
        out[k] = (vals[5].split()[-1], vals[3].split()[-1])
    return out


def preds(file):
    with open(file, "rb") as f:
        truth = pickle.load(f)
        pick = pickle.load(f)
        assert set(truth) == set(pick)
    return pick


def seconds(s):
    h, m, s = map(int, s.split("@")[-1].strip().split(":"))
    return h * 3600 + m * 60 + s


def humans(split):
    suffix = "" if split == "train" else "_genset"
    rows = defaultdict(list)
    cnt = 0
    for f in sorted((HUMAN / ("responses" + suffix)).glob("*.txt")):
        lines = f.read_text().splitlines()
        if len(lines) != 24:
            continue
        events = [dict(ast.literal_eval(v)) for v in lines[1:]]
        catch = [r for r in events if r["video_name"].endswith("_mm.mp4")]
        assert len(catch) == 3
        ok = all(
            r["likert_response"] == CATCH["_".join(r["video_name"].split("_")[:2])]
            for r in catch
        )
        if ok:
            cnt += 1
        prev = None
        for index, r in enumerate(events):
            when = seconds(r["time"])
            gap = (when - prev) % 86400 if prev is not None else None
            prev = when
            if r in catch:
                continue
            rows[r["video_name"]].append(
                {
                    "participant": r["subjectID"],
                    "answer": r["likert_response"],
                    "index": index,
                    "seconds": gap,
                    "qualified": ok,
                }
            )
    rated = pd.read_pickle(HUMAN / ("human_rating_labels_all" + suffix))
    for k, x in rows.items():
        counts = Counter(r["answer"] for r in x if r["qualified"])
        assert counts == rated.loc[k, "relationship"], (
            k[:23],
            counts,
            rated.loc[k, "relationship"],
        )
    print(split, "qualified", cnt, flush=True)
    return rows


def main():
    z = zipfile.ZipFile("PHASE.zip")
    media = Path("media")
    media.mkdir(exist_ok=True)
    gnn = preds(
        OUTPUTS / "PHASE_originalsplit_contextTrue_20230515_SocialGNN_E_20230703"
    )
    lstm = preds(OUTPUTS / "PHASE_originalsplit_withcontext_June28_CueBasedLSTM")
    data = []
    seqs = {}
    people = {}
    for split, file in [
        ("train", "Videos_humanratings"),
        ("test", "Videos_Test_humanratings"),
    ]:
        raw = humans(split)
        labels = simple(split)
        with (SG / "PHASE" / file).open("rb") as f:
            cases = pickle.load(f)
        missing = 0
        for v in sorted(cases, key=lambda a: a["name"]):
            path = v["name"]
            code = key(path) if split == "test" else path
            if code not in labels:
                missing += 1
                continue
            sim, planner = labels[code]
            if sim not in ("friendly", "neutral"):
                continue
            uid = hashlib.sha256(path.encode()).hexdigest()[:10]
            clip = media / (uid + ".mp4")
            buf = z.read(split + "/" + path)
            clip.write_bytes(buf)
            vid = cv2.VideoCapture(
                str(clip), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
            )
            fps = vid.get(5)
            nframes = int(vid.get(7))
            vid.release()
            traj = v["trajectories"]
            length = min(map(len, traj))
            t = np.stack([np.array(x[:length]) for x in traj])
            orig = pickle.loads(z.read(split + "/" + path[:-3] + "pik"))
            cooperative = (
                max(orig["arg"]["alpha"]) > 0 or orig["goals"][0] == orig["goals"][1]
            )
            assert (sim == "friendly") == cooperative
            nstates = len(orig["trajectories"][0])
            stop = 0
            for sequence in orig["trajectories"][:2]:
                vraw = np.array(sequence)
                x = vraw if len(vraw) % 5 == 0 else vraw[1:]
                down = np.vstack([vraw[0], x.reshape(-1, 5, 5).mean(1)])
                motion = (
                    np.flatnonzero((abs(np.diff(down, axis=0)) > 1e-3).all(axis=1)) + 1
                )
                if len(motion):
                    stop = max(stop, int(motion[-1]))
            seconds_total = nframes / fps
            assert length == min(len(down), int(stop + 2 * len(down) / seconds_total))
            duration = min(seconds_total, seconds_total * stop / len(down) + 2)
            seqs[uid] = t
            responses = raw[path]
            for r in responses:
                k = r["participant"]
                if k not in people:
                    people[k] = len(people)
                r["participant"] = people[k]
            data.append(
                {
                    "id": uid,
                    "path": split + "/" + path,
                    "split": split,
                    "simulator": sim,
                    "planner": planner,
                    "gnn": gnn.get(path),
                    "lstm": lstm.get(path),
                    "responses": responses,
                    "author_label": v["social_goals"],
                    "fps": fps,
                    "nframes": nframes,
                    "duration": duration,
                    "frames_used": int(np.ceil(duration * fps)),
                    "nstates": nstates,
                    "length": length,
                    "sha256": hashlib.sha256(buf).hexdigest(),
                }
            )
        print("missing", missing)
    assert len({r["id"] for r in data}) == len(data)
    Path("items.json").write_text(json.dumps(data))
    np.savez_compressed("paths.npz", **seqs)
    print("counts", Counter(r["split"] for r in data))


if __name__ == "__main__":
    main()
