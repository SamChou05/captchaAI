"""Verify immutable project assets and render a reviewed timeline as a silent H.264 film."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


class MediaError(ValueError):
    """The project assets, timeline or encoder could not produce a verified film."""


def ffmpeg_executable():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise MediaError("Install FFmpeg or the imageio-ffmpeg Python package.") from exc


def file_digest(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def verified_path(url, checksum, media_dir, suffix):
    if not isinstance(url, str) or not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum):
        raise MediaError("A media asset is missing its content digest.")
    filename = url.removeprefix("/media/")
    if (not url.startswith("/media/") or not re.fullmatch(r"[a-z0-9_-]+\.[a-z0-9]+", filename)
            or not filename.endswith(f"-{checksum[:16]}{suffix}")):
        raise MediaError("Media must use a content-addressed local /media/ URL.")
    root = Path(media_dir).resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file() or file_digest(path) != checksum:
        raise MediaError(f"Missing or changed project media: {filename}")
    return path


def load_manifest(path, media_dir):
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MediaError("Could not read the project manifest.") from exc
    if not isinstance(manifest, dict) or not all(isinstance(manifest.get(key), str) and manifest[key]
            for key in ("id", "title", "brief")):
        raise MediaError("A project needs an ID, title and brief.")
    if type(manifest.get("max_duration_ms")) is not int or manifest["max_duration_ms"] < 200:
        raise MediaError("Invalid project duration.")
    clips = manifest.get("clips")
    if not isinstance(clips, list) or not clips:
        raise MediaError("The project has no clips.")
    seen = set()
    for clip in clips:
        if (not isinstance(clip, dict) or not isinstance(clip.get("id"), str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", clip["id"]) or clip["id"] in seen
                or not isinstance(clip.get("title"), str) or not clip["title"]
                or type(clip.get("duration_ms")) is not int or clip["duration_ms"] < 200):
            raise MediaError("Invalid clip identity, title or duration.")
        seen.add(clip["id"])
        verified_path(clip.get("src"), clip.get("sha256"), media_dir, ".mp4")
        verified_path(clip.get("poster"), clip.get("poster_sha256"), media_dir, ".jpg")
    return manifest


def render_film(export, media_dir, output_dir):
    run = export.get("run", {})
    if run.get("status") != "complete" or (export.get("review") or {}).get("decision") != "approve":
        raise MediaError("The film is available after approval.")
    run_id = run.get("id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise MediaError("Invalid run ID.")
    manifest = export["manifest"]
    clips = {clip["id"]: clip for clip in manifest["clips"]}
    inputs, filters, identity = [], [], []
    seen = set()
    duration = 0
    timeline = export.get("timeline")
    if not isinstance(timeline, list) or not 0 < len(timeline) <= len(clips):
        raise MediaError("Invalid approved timeline.")
    for index, cut in enumerate(timeline):
        if not isinstance(cut, dict):
            raise MediaError("Invalid approved cut.")
        clip_id = cut.get("clip_id")
        if not isinstance(clip_id, str) or clip_id not in clips or clip_id in seen:
            raise MediaError("Unknown or repeated clip in approved timeline.")
        seen.add(clip_id)
        clip = clips[clip_id]
        start, end = cut.get("in_ms"), cut.get("out_ms")
        if not (type(start) is int and type(end) is int and 0 <= start < end <= clip["duration_ms"]):
            raise MediaError("Invalid approved trim bounds.")
        duration += end - start
        path = verified_path(clip["src"], clip["sha256"], media_dir, ".mp4")
        inputs.extend(["-threads", "2", "-i", str(path)])
        filters.append(f"[{index}:v]trim=start={start / 1000:.3f}:end={end / 1000:.3f},"
                       "setpts=PTS-STARTPTS,fps=24,scale=960:540:force_original_aspect_ratio=decrease,"
                       f"pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{index}]")
        identity.append([clip["sha256"], start, end])
    if duration > manifest["max_duration_ms"]:
        raise MediaError("Timeline exceeds the project duration.")
    filters.append("".join(f"[v{i}]" for i in range(len(timeline))) + f"concat=n={len(timeline)}:v=1:a=0[out]")
    cache_key = hashlib.sha256(json.dumps(["h264-540p24-v1", identity]).encode()).hexdigest()[:20]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{run_id}-{cache_key}.mp4"
    with (directory / f"{run_id}.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.is_file() and destination.stat().st_size:
            return destination
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            subprocess.run([ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-filter_complex_threads", "2", *inputs, "-filter_complex", ";".join(filters),
                            "-map", "[out]", "-map_metadata", "-1", "-an", "-c:v", "libx264", "-threads", "2",
                            "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", "-y", str(temporary)],
                           capture_output=True, check=True, timeout=120)
            if not temporary.stat().st_size:
                raise MediaError("The encoder produced an empty film.")
            os.replace(temporary, destination)
        except (subprocess.SubprocessError, OSError) as exc:
            raise MediaError("The video encoder could not render this timeline.") from exc
        finally:
            temporary.unlink(missing_ok=True)
    return destination
