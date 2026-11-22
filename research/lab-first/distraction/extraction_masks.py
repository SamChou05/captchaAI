"""Prompt the same model for every final recommendation, regardless of its source."""

from transformers import Sam2Model
import torch
import numpy as np
import json, sys
from segments import infer, prep


@torch.inference_mode()
def run():
    m = Sam2Model.from_pretrained(sys.argv[1]).eval().to("mps")
    torch.set_num_threads(1)
    d = np.load("chosen.npz")
    ids = d["id"]
    p = d["points"]
    name = json.load(open("map.json"))
    ans = np.zeros((len(ids), 96, 96), bool)
    for uid, path in name.items():
        ix = np.flatnonzero(ids == uid)
        location = p[ix]
        xy = np.column_stack([location % 96 + 0.5, location // 96 + 0.5])
        x = prep("ALLSTIMULI/" + path + ".jpeg")
        em = m.get_image_embeddings(x)
        pts = torch.tensor(xy / 96 * 1024, dtype=torch.float32, device="mps")
        ans[ix] = infer(m, em, pts)
    np.savez_compressed("chosen_masks.npz", masks=ans)


if __name__ == "__main__":
    run()
