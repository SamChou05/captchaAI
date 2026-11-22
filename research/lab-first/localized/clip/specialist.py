"""Use the existing ImageDoctor checkpoint on the final frame, blind to annotation."""

from pathlib import Path
import sys, json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from doctor import predict

work = ROOT / ".work"
(work / "doctor").mkdir(exist_ok=True)
ids = json.loads((work / "ids.json").read_text())
ids = ids[:288] + ids[384:416]
batch = 16
blocks = [(pos, batch) for pos in range(0, len(ids), batch)]
predict(ids, work, ROOT / "data/imagedoctor.jsonl", blocks, save_maps=True, frame=True)
