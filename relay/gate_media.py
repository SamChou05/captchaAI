"""Cache the still frame that represents a gate option."""
import fcntl
import os
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from .media import MediaError, ffmpeg_executable, verified_path
else:
    from media import MediaError, ffmpeg_executable, verified_path


def gate_frame(clip, milliseconds, media_dir, cache_dir):
    digest = clip.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise MediaError("Invalid clip digest.")
    if type(milliseconds) is not int or not 0 <= milliseconds < clip["duration_ms"]:
        raise MediaError("Frame is outside the clip.")
    directory = Path(cache_dir) / digest
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{milliseconds}.jpg"
    with (directory / f"{milliseconds}.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.is_file() and destination.stat().st_size:
            return destination
        source = verified_path(clip["src"], digest, media_dir, ".mp4")
        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            subprocess.run([ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error",
                            "-ss", f"{milliseconds / 1000:.3f}", "-threads", "1", "-i", str(source),
                            "-frames:v", "1", "-vf", "scale=432:-2", "-q:v", "4", "-threads", "1",
                            "-y", str(temporary)], check=True, capture_output=True, timeout=20)
            if not temporary.stat().st_size:
                raise MediaError("The encoder produced an empty frame.")
            os.replace(temporary, destination)
        except (subprocess.SubprocessError, OSError) as exc:
            raise MediaError("Could not render this option's preview.") from exc
        finally:
            temporary.unlink(missing_ok=True)
    return destination
