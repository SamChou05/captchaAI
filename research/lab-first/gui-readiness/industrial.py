"""Four selected early/later pairs from WaitLens Figure 7."""

import json
import sys
from pathlib import Path

SINGLE = (
    "This shows a mobile app after a user opened a page. Has the primary "
    "response appeared, with sufficient business content for the agent's next "
    "observation? Answer yes if ready and no if it should wait."
)
PAIR = (
    "Two screenshots show one mobile page after an action, in arbitrary order. "
    "One is from before the main business content finishes appearing or updating. "
    "The other is later. Is the SECOND screenshot the later one? Answer yes or no."
)


def extract():
    import pymupdf

    doc = pymupdf.open("wait.pdf")
    page = doc[8]
    assert "Fig. 7. Examples" in page.get_text()
    # Reading order is case 1 early/late, case 2 early/late, etc.
    images = page.get_images()
    assert [i[0] for i in images] == list(range(282, 290))
    for ident, *_ in images:
        pymupdf.Pixmap(doc, ident).save(f"fig7-{ident}.png")


def inspect(port):
    import cv2
    import numpy as np

    from observe import query

    results = []
    for case in range(4):
        pair = [cv2.imread(f"fig7-{282 + 2 * case + delta}.png") for delta in (0, 1)]
        diff = cv2.absdiff(*pair).max(axis=-1)
        edges = []
        for image in pair:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edges.append(float(np.mean(cv2.Canny(gray, 50, 150) != 0)))
        results.append(
            {
                "case": case + 1,
                "changed_exact": float(np.mean(diff > 0)),
                "changed_at_least_16": float(np.mean(diff >= 16)),
                "edge_densities": edges,
                "ready_individually_early_then_late": [
                    query(port, SINGLE, [img]) for img in pair
                ],
                "second_is_later_forward_reverse": [
                    query(port, PAIR, pair),
                    query(port, PAIR, pair[::-1]),
                ],
            }
        )
    Path("industrial.json").write_text(json.dumps(results, indent=2) + "\n")


def compare(port):
    import cv2

    from observe import query

    fields = [
        "package list",
        "merchant details",
        "business status, booking entry and price",
        "first service item and price",
    ]
    results = []
    for case, field in enumerate(fields):
        pair = [cv2.imread(f"fig7-{282 + 2 * case + delta}.png") for delta in (0, 1)]
        instruction = (
            f"Compare the {field} on the mobile screen in image A (first) and image B (second). "
            f"Which image shows the later version with the {field} loaded or updated? Choose A or B."
        )
        results.append(
            {
                "field": field,
                "forward_reverse": [
                    query(port, instruction, order, ("A", "B"))
                    for order in (pair, pair[::-1])
                ],
            }
        )
    Path("industrial_specific.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract()
    elif sys.argv[1] == "compare":
        compare(int(sys.argv[2]))
    else:
        inspect(int(sys.argv[1]))
