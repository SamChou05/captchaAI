"""Fetch a fixed sample of rated opening mechanisms from Articraft-10K."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/articraftresearch/Articraft-10K/677ca9722427dce500873730255874c8c3f07eb2/"
CATEGORIES = {
    "garden_gate",
    "glove_compartment_door",
    "grill_with_hinged_lid",
    "hinged_window_or_hatch",
    "hingeddoor_cabinet",
    "instrument_case_with_hinged_lid",
    "laptop_clamshell",
    "mailbox_with_front_access_door",
    "microwave_oven",
    "pet_door_flap",
    "refrigerator_with_hinged_doors",
    "screwcap_bottle",
    "service_access_panel",
    "sewing_box_with_simple_hinged_lid",
    "sliding_window",
    "tackle_box_with_simple_hinged_lid",
    "toaster_oven",
    "watch_winder_box_with_hinged_lid",
    "wheelie_bin_with_hinged_lid",
    "usb_drive_with_swivel_cover",
}


def fetch(url, dest):
    if not dest.exists():
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "60", url])
        dest.write_bytes(data)


def partitions():
    manifest = Path("manifest.jsonl")
    fetch(BASE + "records_manifest.jsonl", manifest)
    all_rows = [
        r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["category_slug"] in CATEGORIES and r["rating"]
    ]
    heldout = [
        r
        for r in all_rows
        if r["rated_by"]
        and r["secondary_rated_by"]
        and r["secondary_rating"]
        and r["rated_by"] != r["secondary_rated_by"]
    ]

    reserved = {r["prompt_preview"] for r in heldout}
    training = [
        r
        for r in all_rows
        if r["model_id"] == "gpt-5.4"
        and r["secondary_rating"] is None
        and r["prompt_preview"] not in reserved
    ]
    return heldout, training


def download(record):
    root = (
        BASE + "records/" + record["record_id"] + "/revisions/" + record["active_revision_id"] + "/"
    )
    dest = Path("records") / record["record_id"]
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["model.py", "prompt.txt"]:
        fetch(root + name, dest / name)


if __name__ == "__main__":
    heldout, training = partitions()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, heldout + training))
