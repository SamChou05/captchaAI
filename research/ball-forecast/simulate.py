"""Reproduce the ball-forecast features with the original Experiment 1 simulator.

Pass a physics_abstraction checkout at 9908c86d4f4c678d5a8aa15826456af9bf19f7fc.
The script verifies observations.csv and prints the regenerated features as CSV.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.stats import norm, qmc


def simulate(scene, position):
    import objects
    import simulation

    bodies = [
        objects.Ball(position.tolist()),
        objects.Goal(*scene["goal_args"]),
        objects.PlinkoBorder(),
        objects.BottomBorder(),
    ]
    bodies.extend(objects.Container(*args) for args in scene.get("container_args", []))
    bodies.extend(objects.Line(*args) for args in scene.get("line_args", []))
    physics = simulation.Physics()
    world = simulation.Scene(physics, bodies, simulation.Graphics())
    world.instantiate_scene()
    world.run(view=False)
    hit = int(physics.handlers["ball_goal"].data["colliding"])
    ramp_contact = int(physics.handlers["ball_container"].data["colliding"])
    return hit, physics.tick, ramp_contact


def features(scene, draws):
    start = np.asarray(scene["ball_args"][0])
    hit, ticks, ramp = simulate(scene, start)
    result = {"hit": hit, "ticks_exact": ticks, "ramp_contact": ramp}
    # The original generator perturbs each starting coordinate by 2% of
    # its value. A fixed 12 px SD corresponds to 3 px at the study's scale.
    for name, offsets in (
        ("p_hit_original_2pct", draws * start * 0.02),
        ("p_hit_sigma12", draws * 12),
    ):
        hits = sum(simulate(scene, start + offset)[0] for offset in offsets)
        result[name] = hits / len(draws)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="physics_abstraction checkout")
    source_dir = parser.parse_args().source_dir.resolve()
    scenes = source_dir / "data" / "json" / "pilot3"
    if not scenes.is_dir():
        parser.error(f"missing {scenes}, check the source revision")
    sys.path.insert(0, str(source_dir / "python"))
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    # The historical helper imports OpenCV for video encoding. Its headless
    # physics run uses no OpenCV functions.
    sys.modules.setdefault("cv2", ModuleType("cv2"))

    with Path(__file__).with_name("observations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 48 or len({row["source_file"] for row in rows}) != 48:
        raise ValueError("Expected all 48 distinct Experiment 1 scenes")
    # Use the same 128 Gaussian perturbations for both noise scales and
    # every scene. Neither simulator nor noise uses human responses.
    draws = norm.ppf(qmc.Sobol(d=2, scramble=True, seed=2112).random_base2(7))
    verified = []
    for row in rows:
        source_file = row["source_file"]
        scene = json.loads((scenes / source_file).with_suffix(".json").read_text())
        predicted = features(scene, draws)
        outcome = {"yescol": 1, "nocol": 0}[source_file.split("_")[1]]
        for name, value in predicted.items():
            expected = outcome if name == "hit" else float(row[name])
            if value != expected:
                raise ValueError(
                    f"{row['trial']} {name}: expected {expected}, reproduced {value}"
                )
        verified.append({"trial": row["trial"], **predicted})

    writer = csv.DictWriter(sys.stdout, fieldnames=list(verified[0]))
    writer.writeheader()
    writer.writerows(verified)
    print(
        f"Verified outcomes and four features for {len(verified)} trials.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
