"""Compile selected household source programs using the authors' public legacy harness."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from agent.compiler import compile_urdf_report


def compile_record(path):
    output = path / "native.json"
    if output.exists():
        return
    script = path / "model.py"
    result = {}
    try:
        rep = compile_urdf_report(script, rewrite_visual_glb=False)
        urdf = rep.urdf_xml
        flags = rep.signal_bundle
        result["passed"] = True
    except Exception as e:  # noqa: BLE001 - record failures from each external program
        result = {"passed": False, "error": str(e)[:200]}
        flags = getattr(e, "compile_signal_bundle", None)
        urdf = getattr(e, "compiled_urdf_xml", None)
    if urdf:
        (path / "prepared.urdf").write_text(urdf)
        result["compiled"] = True
    if flags is not None:
        for level in ("warning", "failure", "note"):
            result[level] = sum(s.severity == level for s in flags.signals)
    output.write_text(json.dumps(result))


if __name__ == "__main__":
    paths = [p.resolve().parent for p in sorted(Path("records").glob("*/model.py"))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_record, paths))
