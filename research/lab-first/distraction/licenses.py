"""Review item-scoped source licenses for ordinary pilot examples."""

import re, json, html, subprocess
from pathlib import Path
import io, hashlib
from PIL import Image
from scipy.fft import dctn
import numpy as np
from concurrent.futures import ThreadPoolExecutor


def load(url):
    r = subprocess.run(["curl", "-fsSL", "--max-time", "17", url], capture_output=True)
    return r.stdout if r.returncode == 0 else b""


def phash(pic):
    arr = np.asarray(pic.convert("L").resize((32, 32)), dtype=float)
    a = dctn(arr, norm="ortho")[:8, :8].ravel()[1:]
    return a > np.median(a)


def check(filename):
    path = Path(filename)
    number = path.stem[1:]
    if not number.isdigit():
        return None
    data = load("https://www.flickr.com/photo.gne?id=" + number).decode(
        "utf-8", errors="replace"
    )
    m = re.search(
        r'"license"\s*:\s*"(https://creativecommons.org/licenses/by(?:-sa)?/[.0-9]+/)"',
        data,
    )
    if not m:
        return None
    rights = m[1]
    author = re.search(
        r'class="owner-name [^>]*title="Go to ([^"]+)’s photostream"', data
    )
    address = re.search(
        r'"acquireLicensePage"\s*:\s*"(https://www.flickr.com/photos/[^/]+/'
        + number
        + '/?)"',
        data,
    )
    title = re.search(r'<meta property="og:title" content="([^"]*)"', data)
    pic = re.search(
        r'<meta property="og:image" content="(https://live.staticflickr.com/\d+/'
        + number
        + '_[a-z0-9_]+.jpg)"',
        data,
    )
    if not all([author, address, title, pic]):
        return None
    raw = load(pic[1])
    if not raw:
        return None
    other = Image.open(io.BytesIO(raw))
    orig = Image.open(filename)
    distance = int((phash(orig) != phash(other)).sum())
    if distance > 6:
        return None
    return dict(
        stem=path.stem,
        source=address[1],
        creator=html.unescape(author[1]),
        license=rights,
        title=html.unescape(title[1]),
        perceptual_hash_distance=distance,
        mit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    # Unmarked public thumbnails containing ordinary outdoor scenes, animals and objects.
    choices = [
        5,
        7,
        9,
        11,
        13,
        14,
        17,
        18,
        19,
        22,
        23,
        26,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        37,
        40,
        41,
        42,
        44,
        48,
        49,
        50,
        51,
        52,
        58,
        60,
        62,
        63,
        65,
        66,
        68,
        69,
        70,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        81,
        82,
        83,
        84,
        86,
        87,
        90,
        92,
        94,
        95,
        96,
        97,
        98,
        99,
        101,
        102,
        104,
        105,
        107,
        111,
        112,
        116,
        118,
        120,
        122,
        123,
        124,
        125,
        127,
        128,
        129,
        132,
        133,
        134,
        135,
        136,
        138,
        139,
    ]
    candidates = json.load(open("candidates.json"))
    urls = [candidates[i] for i in choices]
    with ThreadPoolExecutor(3) as pool:
        result = [p for p in pool.map(check, urls) if p]
    print(json.dumps(result, indent=2))
