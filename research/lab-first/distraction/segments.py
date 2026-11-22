"""SAM 2.1 Tiny mask of each reviewer point and each automatic suggestion."""

from PIL import Image
import numpy as np, torch, json, sys, time
import torch.nn.functional as F
from transformers import Sam2Model


def prep(path):
    a = np.asarray(Image.open(path).convert("RGB")).copy()
    x = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(
        x, (1024, 1024), mode="bilinear", align_corners=False, antialias=True
    )
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((x - mean) / sd).to("mps")


def infer(m, em, tens):
    res = []
    for p in tens.split(8):
        x = m(
            image_embeddings=em,
            input_points=p[None, :, None],
            input_labels=torch.ones((1, len(p), 1), device="mps", dtype=torch.int32),
            multimask_output=True,
        )
        winner = x.iou_scores[0].argmax(-1)
        a = x.pred_masks[0][torch.arange(len(p), device="mps"), winner]
        v = F.interpolate(
            a[:, None], size=(96, 96), mode="bilinear", align_corners=False
        )
        res.append((v[:, 0] > 0).cpu().numpy())
    return np.concatenate(res)


@torch.inference_mode()
def run(path):
    torch.set_num_threads(2)
    m = Sam2Model.from_pretrained(path).to("mps").eval()
    confirm = len(sys.argv) > 2 and sys.argv[2] == "confirm"
    prefix = "../" if confirm else ""
    images = json.load(open("map.json"))
    marks = dict(np.load("marks.npz"))
    opt = dict(np.load("options.npz"))
    nc = opt["points"].shape[1]
    auto = np.zeros((len(images), nc, 96, 96), bool)
    user = np.zeros_like(marks["mask"])
    subjects = np.zeros((len(images), 96, 96), bool)
    tic = time.monotonic()
    for j, uid in enumerate(opt["ids"]):
        r = np.flatnonzero((marks["id"] == uid) & (marks["components"] > 0))
        if confirm:
            r = r[:0]
        pts = np.column_stack([marks["x"][r], marks["y"][r]])
        pts = np.vstack([opt["points"][j], pts])
        tens = torch.tensor(pts * 1024.0, dtype=torch.float32, device="mps")
        em = m.get_image_embeddings(
            prep(prefix + "ALLSTIMULI/" + images[uid] + ".jpeg")
        )
        both = infer(m, em, tens)
        if not confirm:
            box = torch.tensor(
                opt["subject"][j] * 1024.0, dtype=torch.float32, device="mps"
            )
            pred = m(
                image_embeddings=em, input_boxes=box[None, None], multimask_output=False
            )
            s = F.interpolate(
                pred.pred_masks[0], size=(96, 96), mode="bilinear", align_corners=False
            )
            subjects[j] = (s[0, 0] > 0).cpu().numpy()
        auto[j] = both[:nc]
        user[r] = both[nc:]
        if j % 32 == 0:
            print(j, round(time.monotonic() - tic, 1), flush=True)
    extra = {} if confirm else dict(user=user, subject=subjects)
    np.savez_compressed("segments.npz", auto=auto, ids=opt["ids"], **extra)


if __name__ == "__main__":
    run(sys.argv[1])
