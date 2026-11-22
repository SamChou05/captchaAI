"""Fetch the publishers' prototypes into the working directory."""

import re
import subprocess
from pathlib import Path

from PIL import Image, ImageSequence

canada = "https://wet-boew.github.io/wet-boew-documentation/research/"
viget = "https://s3.amazonaws.com/viget.com/legacy/uploads/image/blog/"
urls = {
    "ca.html": canada + "2018-21-ux.html",
    "ca-results.png": canada + "2018-assets/first-click-test-results.png",
    "headers.png": "https://assets.viget.com/wral-headers-stacked.png",
    "v1.gif": viget + "figure1.gif",
    "v2.png": viget + "figure2.png",
    "v3.png": viget + "figure3.png",
}
for i in range(1, 8):
    urls[f"ca{i}.png"] = canada + f"2018-assets/search-clicktest-{i}.png"
for name, url in urls.items():
    if not Path(name).exists():
        subprocess.run(["curl", "-fLsS", url, "-o", name], check=True)

scenario = re.search(
    r"Scenario:</strong> “([^”]+)”", Path("ca.html").read_text()
).group(1)
Path("scenario.txt").write_text(scenario)
subprocess.run(["shasum", "-a", "256", "-c", "inputs.sha256"], check=True)
with Image.open("v1.gif") as image:
    for i, frame in enumerate(ImageSequence.Iterator(image)):
        frame.convert("RGB").save(f"design{i}.png")
with Image.open("headers.png") as image:
    for i, (top, bottom) in enumerate(
        [(13, 162), (192, 285), (312, 406), (434, 528)], 1
    ):
        image.crop((14, top, 1044, bottom)).convert("RGB").save(f"wr{i}.png")
