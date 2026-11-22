import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

rev = "c19eb323cd802add5c3d2840ff13044061364867"
root = "https://huggingface.co/datasets/microsoft/CUAVerifierBench/resolve/" + rev + "/"
split = "fara7b_om2w_browserbase"
files = ["annotations/" + split + "-00000-of-00001.parquet"] + [
    "trajectories/" + split + f"-0000{i}-of-00002.parquet" for i in (0, 1)
]


def main():
    dest = Path("raw")
    dest.mkdir(exist_ok=True)

    def get(item):
        f, sha = item
        out = dest / Path(f).name
        if not out.exists():
            with (
                urllib.request.urlopen(root + f, timeout=80) as r,
                out.with_suffix(".part").open("wb") as w,
            ):
                while b := r.read(1 << 20):
                    w.write(b)
            out.with_suffix(".part").rename(out)
        with out.open("rb") as r:
            actual = hashlib.file_digest(r, "sha256").hexdigest()
        if sha:
            assert actual == sha
        print(f, actual, flush=True)

    with ThreadPoolExecutor(max_workers=3) as p:
        list(
            p.map(
                get,
                zip(
                    files,
                    [
                        "10d459cf76e888de082534be156f60974176617242ce5ebdaac554461468ab84",
                        "00f6083c3465d9644a51ec6279d6bc13795375d2c5f6deb00e2322210076654a",
                        "79b22396664658e548c2c0ef3e4e5b28760265cf701724bb6a1edae6ae47122e",
                    ],
                ),
            )
        )


if __name__ == "__main__":
    main()
