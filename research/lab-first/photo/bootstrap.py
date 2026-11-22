"""Prepare the official small model archive from a local zip."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

rev = "91fc667abc84a32dec5b2ff15e4aca9994c3cb75"
dest = Path("cache/PrefLUT-main")
with ZipFile("preflut.zip") as z:
    assert z.comment.decode() == rev
    for name in z.namelist():
        rel = name.split("/", 1)[1]
        if not rel.startswith(("code/", "weights/")) or name.endswith("/"):
            continue
        f = dest / rel
        assert f.resolve().is_relative_to(dest.resolve())
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(z.read(name))
assert (
    hashlib.sha256((dest / "weights/preflut.pt").read_bytes()).hexdigest()
    == "63e4fbc12d3bd770f99fc4160412a9fcfc2ab24032a47a132580457bbf167519"
)
