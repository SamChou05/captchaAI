"""Pack, restore or check the original six flight LoRA controls using only the standard library."""

import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import secrets
import stat
from zipfile import ZIP_STORED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
FLIGHT = HERE.parents[2]
DEFAULT_ROOT = FLIGHT / ".local/model-study/main-da6b7d422e97"
DEFAULT_BUNDLE = HERE / "controls.zip"
ADAPTERS = sorted(f"{arm}-{seed}" for arm in ("solo", "stitched") for seed in (7, 17, 27))
FILES = ("adapter_config.json", "adapters.safetensors", "training.json")
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def historical_hashes():
    original = json.loads((HERE.parent / "summary.json").read_bytes())["training"]["fits"]
    locks = [json.loads(path.read_bytes())["inputs"] for path in (
        FLIGHT / "history-ablation.lock.json", FLIGHT / "multi-collection/design.lock.json")]
    hashes = {}
    for name in ADAPTERS:
        for filename in FILES:
            key = f"{name}/{filename}"
            if filename == "training.json":
                # The published RPC response adds only "ok" to the on-disk record.
                fields = {k: v for k, v in original[name].items() if k != "ok"}
                digest = sha256(json.dumps(fields).encode()).hexdigest()
            else:
                digest = locks[0][key]
                if digest != locks[1][key]:
                    raise ValueError(f"Study locks disagree on {key}")
            hashes["adapters/" + key] = digest
    return hashes


def checked(data, digest, name):
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def comment():
    return (HERE / "NOTICE").read_bytes() + b"\n\n" + (HERE / "LICENSE").read_bytes()


def pack_bytes(contents):
    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        archive.comment = comment()
        for key, data in sorted(contents.items()):
            info = ZipInfo(key, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data, compress_type=ZIP_STORED)
    return out.getvalue()


def bundle_files(path, hashes):
    if path.stat().st_size > 3_000_000:
        raise ValueError("Unexpected control bundle size")
    with ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != len(hashes) or set(archive.namelist()) != set(hashes):
            raise ValueError("Unexpected, duplicate or missing bundle member")
        if archive.comment != comment():
            raise ValueError("Missing or changed bundle attribution")
        contents = {}
        for member in members:
            if (member.compress_type != ZIP_STORED or member.file_size > 400_000
                    or not stat.S_ISREG(member.external_attr >> 16)):
                raise ValueError(f"Unexpected member format for {member.filename}")
            contents[member.filename] = checked(archive.read(member), hashes[member.filename], member.filename)
        return contents


@contextmanager
def directory(path, *, parent=None, create=False):
    if create:
        try:
            os.mkdir(path, dir_fd=parent)
        except FileExistsError:
            pass
    fd = os.open(path, DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def read_file(parent, name, limit):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        status = os.fstat(stream.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_size > limit:
            raise ValueError(f"Unexpected file type or size for {name}")
        return stream.read(limit + 1)


def publish(parent, name, data):
    # A hard link publishes a complete file without ever replacing an existing
    # object. Directory descriptors keep writes anchored if a path is renamed.
    temporary = ".flight-restore-" + secrets.token_hex(12)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        try:
            os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        except FileExistsError:
            if read_file(parent, name, len(data)) != data:
                raise ValueError(f"Refusing to replace differing {name}") from None
    finally:
        os.unlink(temporary, dir_fd=parent)


def archive_files(root, hashes, contents=None):
    restore = contents is not None
    if restore:
        root.parent.mkdir(parents=True, exist_ok=True)
    found, pending = {}, []
    with ExitStack() as stack:
        root_fd = stack.enter_context(directory(root, create=restore))
        adapters_fd = stack.enter_context(directory("adapters", parent=root_fd, create=restore))
        for adapter in ADAPTERS:
            folder = stack.enter_context(directory(adapter, parent=adapters_fd, create=restore))
            for filename in FILES:
                key = f"adapters/{adapter}/{filename}"
                try:
                    data = read_file(folder, filename, 400_000)
                except FileNotFoundError:
                    if not restore:
                        raise
                    pending.append((folder, filename, contents[key]))
                    continue
                found[key] = checked(data, hashes[key], key)
        # Inspect every existing file before installing the first missing file.
        for folder, filename, data in pending:
            publish(folder, filename, data)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("restore", "verify", "pack"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Study archive root containing adapters/")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Input or output control archive")
    args = parser.parse_args()
    hashes = historical_hashes()
    if args.command == "pack":
        data = pack_bytes(archive_files(args.root, hashes))
        with directory(args.bundle.absolute().parent.resolve(strict=True)) as dest:
            publish(dest, args.bundle.name, data)
    else:
        contents = bundle_files(args.bundle, hashes)
        if args.command == "restore":
            archive_files(args.root, hashes, contents)
        archive_files(args.root, hashes)
    print(f"{args.command}: verified {len(hashes)} files for six adapters, archive root {args.root}")


if __name__ == "__main__":
    main()
