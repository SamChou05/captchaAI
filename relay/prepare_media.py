"""Build the three local editor proxies from the pinned GDPval reference archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

if __package__:
    from .media import MediaError, ffmpeg_executable, file_digest, load_manifest
else:
    from media import MediaError, ffmpeg_executable, file_digest, load_manifest


ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "04fe2846f45b476d5231b53beeae767a58192af99dda94de9011bc2fb24919af"
REVISION = "11e7900cdcac61bc4daf59e65feb238acda98fbf"
SOURCE_PAGE = "https://huggingface.co/datasets/openai/gdpval/viewer/default/train?row=58"
ARCHIVE_URL = (f"https://huggingface.co/datasets/openai/gdpval/resolve/{REVISION}/"
               "reference_files/04fe2846f45b476d5231b53beeae767a/reel%20footage.zip")
# IDs, original filenames, titles, source start, proxy length and poster offset (milliseconds).
SELECTION = [
    ("castle", "CastleExplosion(TyFlow+Phoenix).mp4", "Castle explosion", 0, 7500, 800),
    ("ocean", "Boat_OceanSim_w_Tentacles(TyFlow+Phoenix).mp4", "Ocean encounter", 4250, 7500, 5920),
    ("helicopter", "Helicopter_DustSim(TyFlow+Phoenix).mp4", "Helicopter landing", 0, 5000, 750),
]


def build(archive, destination):
    if file_digest(archive) != ARCHIVE_SHA256:
        raise MediaError("Source archive SHA-256 does not match the pinned GDPval fixture.")
    media_dir = destination / "static" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    executable = ffmpeg_executable()
    with tempfile.TemporaryDirectory(dir=destination) as scratch_dir:
        scratch = Path(scratch_dir)

        def prepare(spec):
            clip_id, filename, title, start, length, poster_offset = spec
            member = "reel footage/" + filename
            source = scratch / filename
            with ZipFile(archive) as bundle, bundle.open(member) as original, source.open("wb") as output:
                shutil.copyfileobj(original, output)
            proxy = scratch / f"{clip_id}.mp4"
            poster = scratch / f"{clip_id}.jpg"
            base = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2"]
            subprocess.run([*base, "-ss", f"{start / 1000:.3f}", "-i", str(source), "-t", f"{length / 1000:.3f}",
                            "-map", "0:v:0", "-map_metadata", "-1", "-an", "-vf", "fps=24,scale=960:540,setsar=1",
                            "-c:v", "libx264", "-threads", "2", "-preset", "medium", "-crf", "23",
                            "-maxrate", "2M", "-bufsize", "3M",
                            "-g", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(proxy)], check=True)
            subprocess.run([*base, "-ss", f"{poster_offset / 1000:.3f}", "-i", str(proxy),
                            "-frames:v", "1", "-q:v", "3", str(poster)], check=True)
            checksums = [file_digest(path) for path in (proxy, poster)]
            urls = []
            for path, digest in zip((proxy, poster), checksums):
                immutable_name = f"{clip_id}-{digest[:16]}{path.suffix}"
                os.replace(path, media_dir / immutable_name)
                urls.append("/media/" + immutable_name)
            return {"id": clip_id, "title": title, "duration_ms": length, "src": urls[0], "poster": urls[1],
                    "sha256": checksums[0], "poster_sha256": checksums[1], "poster_offset_ms": poster_offset,
                    "source_member": member, "source_offset_ms": start, "source_sha256": file_digest(source)}

        with ThreadPoolExecutor(max_workers=len(SELECTION)) as pool:
            clips = list(pool.map(prepare, SELECTION))
        manifest = {
            "id": "goodsin-visual-rough-cut-v1", "title": "Goodsin Studios · Visual rough cut",
            "brief": "Make a fast visual-effects reel of up to 12 seconds. Open with a strong shot and choose cuts that keep the action clear.",
            "max_duration_ms": 12000, "width": 960, "height": 540, "fps": 24, "audio": False,
            "source": {
                "dataset": "OpenAI GDPval", "task_id": "75401f7c-396d-406d-b08e-938874ad1045",
                "url": SOURCE_PAGE, "revision": REVISION, "archive_url": ARCHIVE_URL,
                "archive_sha256": ARCHIVE_SHA256,
                "scope": "Three silent excerpts from the 13 source videos for the Goodsin Studios showreel. "
                         "This pilot tests handoffs and exports a rough cut with its own 12-second brief.",
            },
            "clips": clips,
        }
        staged = scratch / "manifest.json"
        staged.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        load_manifest(staged, media_dir)
        os.replace(staged, destination / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded reel footage.zip from the pinned GDPval reference")
    parser.add_argument("--output", type=Path, default=ROOT, help="Project root for manifest.json and static/media/")
    args = parser.parse_args()
    build(args.archive, args.output)
