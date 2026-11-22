"""Fetch pinned public task geometry, original study materials and Meta's outcome bank."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

BASE = "https://sarahawu.github.io/phyre_user_study/"
CDN = "https://cdn.jsdelivr.net/npm/planck@"
SOURCES = {
    "cache.gz": (
        "https://dl.fbaipublicfiles.com/phyre/simulation_cache/v1/100000/ball/simulation_cache.gz",
        "14c516c13836461a06bfa5bd83392f7d77432bf64cc430338eaa20c50236ba0a",
    ),
    "trial_ids.js": (
        BASE + "js/trial_ids.js",
        "176b33084b256081f7be4c85436870145151f2861fc8663f3ed697e40df3cf7d",
    ),
    "all_trial_info.js": (
        BASE + "js/all_trial_info.js",
        "604c58ea10328688d90410b24d9c254d8a886c90d80c2ce9f8d6efa99bbaef4e",
    ),
    "game.js": (
        BASE + "js/utils-planck.js",
        "e9a62b52479cba669f672b3a3817c9cb1c5738934ca8733c63440d7fe22b7393",
    ),
    "utils.js": (
        BASE + "js/utils.js",
        "eb3a2b6e7c98dbeaa2908e32eddce038cd369e2fbce2c6427ed373b2c2c9a2e4",
    ),
    "intro.js": (
        BASE + "intro/intro.js",
        "aa28266c0a2f2fbb89a57c62df351066bad3172607b0686f95b9ab92ede624ed",
    ),
    "plugin-phyre-planck.js": (
        BASE + "js/plugin-phyre-planck.js",
        "8bb0356de44318970deb369c27bdf8e3f395523b23da7424e50ca404b101552d",
    ),
    "planck.min.js": (
        CDN + "1.5.1/dist/planck.min.js",
        "d8969bbbc62bfd1d6692e71f8d832a6de6d41aa6143e4c16062ab1f9741e94c4",
    ),
    "planck130.js": (
        CDN + "1.3.0/dist/planck.min.js",
        "3a6eab4983e58726fd8bf7a3ef8b594f069649b0da3d81a7a02d7cbb63963493",
    ),
}


def download(name):
    url, sha = SOURCES[name]
    target = Path(name)
    tmp = target if target.exists() else target.with_suffix(".part")
    if tmp != target:
        with urllib.request.urlopen(url, timeout=90) as resp, tmp.open("wb") as f:
            shutil.copyfileobj(resp, f)
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    if tmp != target:
        tmp.replace(target)


def main():
    for name in SOURCES:
        download(name)
    for path, js in [
        ("engine.cjs", "planck.min.js"),
        ("engine130.cjs", "planck130.js"),
    ]:
        parts = [
            f'const planck = require("./{js}");',
            Path("utils.js").read_text(),
            Path("game.js").read_text(),
            "module.exports = {planck, CONSTANTS, COLORS, add_bodies, Circle, all_stopped, overlapping};",
        ]
        Path(path).write_text("\n".join(parts))


if __name__ == "__main__":
    main()
