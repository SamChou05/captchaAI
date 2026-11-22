"""Compute independent full-reference perceptual distances on held-out PieAPP outputs."""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DEVICE = os.environ.get("DEVICE", "cpu")
DATA = ROOT / "PieAPP_dataset_CVPR_2018"
os.environ.setdefault("TORCH_HOME", str(ROOT / "torch"))


def array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def make_base(milo_path):
    import lpips

    milo_path = milo_path.resolve()
    sys.path.insert(0, str(milo_path))
    from MILO_runner import MILO

    we_start = Path.cwd()
    os.chdir(milo_path)
    milo = MILO().eval().to(DEVICE)
    os.chdir(we_start)
    squeeze = lpips.LPIPS(net="squeeze", verbose=False).eval().to(DEVICE)

    def f(reference, distorted):
        r = reference.expand_as(distorted).contiguous()
        mask = milo.mask_generator(r, distorted)
        diff = r - distorted
        mse = diff.square().mean(dim=(1, 2, 3))
        err = (mask * diff.abs()).mean(dim=(1, 2, 3))
        return [mse, err, squeeze(r, distorted, normalize=True).flatten()]

    return ["mse", "milo", "lpips_squeeze"], f, 5


def make_full():
    import lpips
    from DISTS_pytorch import DISTS

    dists = DISTS().eval().to(DEVICE)
    alex = lpips.LPIPS(net="alex", verbose=False).eval().to(DEVICE)
    vgg = lpips.LPIPS(net="vgg", verbose=False).eval().to(DEVICE)

    def f(reference, distorted):
        d = dists(reference, distorted).flatten()
        a = alex(reference, distorted, normalize=True).flatten()
        v = vgg(reference, distorted, normalize=True).flatten()
        return [d, a, v]

    return ["dists", "lpips_alex", "lpips_vgg"], f, 5


def make_pie():
    from PieAPPv0pt1_PT import PieAPP

    model = PieAPP(1, 1)
    state = torch.load(ROOT / "PieAPP-model.pth", map_location="cpu")
    state["ref_score_subtract.weight"] = state["ref_score_subtract.weight"].reshape(
        1, 1
    )
    model.load_state_dict(state)
    model.eval().to(DEVICE)
    # Authors' sparse sampling, 27-pixel stride and final boundary position.
    positions = [*range(0, 192, 27), 192]
    last_ref, features = None, None

    def extract(img):
        bgr = (img[0].flip(0) * 255).round()
        patches = torch.stack(
            [bgr[:, u : u + 64, v : v + 64] for u in positions for v in positions]
        )
        model.num_patches = len(patches)
        return model.compute_features(patches)

    def f(reference, distorted):
        nonlocal last_ref, features
        if reference is not last_ref:
            last_ref, features = reference, extract(reference)
        ms, coarse = extract(distorted)
        score = model.ref_score_subtract(
            0.01 * model.fc2_score(torch.relu(model.fc1_score(features[0] - ms)))
        )
        weight = (
            model.fc2_weight(torch.relu(model.fc1_weight(features[1] - coarse))) + 1e-6
        )
        return [((weight * score).sum() / weight.sum()).view(1)]

    return ["pieapp"], f, 1


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metric", choices=["base", "full", "pie"])
    ap.add_argument("--milo", type=Path, default=Path("milo"))
    args = ap.parse_args()
    torch.set_num_threads(3)
    if args.metric == "base":
        fields, calc, size = make_base(args.milo)
    elif args.metric == "full":
        fields, calc, size = make_full()
    else:
        fields, calc, size = make_pie()
    out = ROOT / f"features_{args.metric}{os.environ.get('SUFFIX', '')}.csv"
    with out.open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["image", *fields])
        for ref in sorted((DATA / "reference_images/test").glob("*.png")):
            x = (
                torch.from_numpy(array(ref))
                .permute(2, 0, 1)[None]
                .float()
                .contiguous()
                .to(DEVICE)
                / 255
            )
            paths = sorted((DATA / "distorted_images/test" / ref.stem).glob("*.png"))
            assert len(paths) == 15, ref
            if args.metric != "base":
                paths = [
                    p
                    for p in paths
                    if any(
                        k in p.name.lower() for k in ("superres", "deblur", "denois")
                    )
                ]
            for j in range(0, len(paths), size):
                files = paths[j : j + size]
                stack = np.stack([array(p) for p in files])
                y = (
                    torch.from_numpy(stack)
                    .permute(0, 3, 1, 2)
                    .float()
                    .contiguous()
                    .to(DEVICE)
                    / 255
                )
                scores = torch.stack(calc(x, y), dim=-1)
                for path, row in zip(files, scores.tolist()):
                    wr.writerow([path.name, *row])
            f.flush()


if __name__ == "__main__":
    main()
