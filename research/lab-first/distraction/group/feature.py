"""Features for one additional suggestion after a selected region has been excluded."""

from functools import lru_cache

import numpy as np
from scipy import ndimage as nd

from inputs import index


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def sampled(arr, x, y):
    return np.stack(
        [nd.gaussian_filter(v.astype("float32"), sigma=1.5)[y, x] for v in arr]
    )


def smooth_mean(values, weights):
    return (weights @ values + values.mean(0)) / (weights.sum() + 1.0)


class Factory:
    def __init__(self, d):
        self.d = d
        self.blocks = {}

    @lru_cache(maxsize=256)
    def photo(self, j):
        data = self.d
        photo = data.ids[j]
        coords = data.candidates[j]
        x, y = coords.T
        # Local features include an external distractor predictor trained on unused photos, UNISAL,
        # DINOv2, image geometry, hue, gradients and saliency.
        v = data.dense[j, y // 4, x // 4]
        z = data.dense[j, :, :, 15:]
        masks = data.seg["auto"][j]
        proposal = masks[:, y, x].T
        pt = data.opt["points"][j]
        near = np.exp(
            -np.sum((coords[:, None, :] / 96 - pt[None, :, :]) ** 2, -1) / 0.015
        )
        static = np.column_stack(
            [v[:, :15], proposal, near, data.seg["subject"][j, y, x]]
        )
        hist = data.old[photo]
        painted = data.m["mask"][hist]
        second = np.stack([data.target[k].secondary for k in hist])
        primary = np.stack([data.target[k].primary for k in hist])
        labels = np.stack([data.target[k].labels for k in hist])
        hs = sampled(second, x, y)
        hu = sampled(painted, x, y)
        histbase = np.column_stack([hu.mean(0), hs.mean(0), hu.max(0), hs.max(0)])
        return dict(
            static=static,
            history=histbase,
            z=z,
            emb=unit(z[y // 4, x // 4]),
            coords=coords,
            oldseg=data.seg["user"][hist],
            hprimary=primary,
            hlabels=labels,
            hloc=labels[:, y, x],
            historical=data.xy[hist],
            hs=hs,
            hu=hu,
        )

    def user(self, i, variant="true", provided=None):
        j = self.d.photo(i)
        s = self.photo(j)
        xy, seg = self.d.alt(i, variant) if provided is None else provided
        px, py = index(xy)
        weights = seg.reshape(24, 4, 24, 4).sum(axis=(1, 3))
        centroid = (
            np.mean(np.argwhere(seg), axis=0)[::-1] if seg.any() else np.array([px, py])
        )
        z = s["z"]
        regional = unit((weights[..., None] * z).sum(axis=(0, 1)))
        localized = unit(z[py // 4, px // 4])
        ext = s["static"][:, 0]

        def visual(p, query):
            sim = s["emb"] @ query
            delta = np.abs(s["coords"] - p) / 96
            dist = np.linalg.norm(delta, axis=1)
            close = np.exp(-dist * dist / 0.05)
            return np.column_stack(
                [
                    sim,
                    ext * sim,
                    dist,
                    close,
                    ext * close,
                    np.exp(-(delta**2) / 0.03),
                    np.max(s["static"][:, 15:23], axis=1) * sim,
                ]
            )

        reg = visual(centroid, regional)
        fine = visual([px, py], localized)
        old = s["oldseg"]
        iou = np.sum(old & seg, axis=(1, 2)) / np.maximum(
            1, np.sum(old | seg, axis=(1, 2))
        )
        weights = s["hprimary"][:, py, px].astype(float)
        dist = np.sum((s["historical"] - xy) ** 2, axis=1)
        close = np.exp(-dist / 0.05)
        # If an earlier person marked the selected point, exclude that person’s connected
        # component at the click and use only their additional disconnected marks.
        code = s["hlabels"][:, py, px]
        yes = (code != 0).astype(float)
        others = s["hu"] * (s["hloc"] != code[:, None])
        # Fallback to the old aggregate rather than force a zero when nobody else selected the point.
        group = (yes @ others + s["hs"].mean(0)) / (1 + yes.sum())
        history_reg = np.column_stack(
            [
                smooth_mean(s["hs"], iou),
                smooth_mean(s["hu"], iou),
                s["history"][:, 0] * reg[:, 0],
                s["history"][:, 1] * reg[:, 0],
            ]
        )
        history_fine = np.column_stack(
            [
                smooth_mean(s["hs"], weights),
                smooth_mean(s["hs"], close),
                group,
                s["history"][:, 0] * fine[:, 0],
                s["history"][:, 1] * fine[:, 0],
            ]
        )
        arrays = {
            "static": s["static"],
            "region": reg,
            "point": fine,
            "history": s["history"],
            "hist_region": history_reg,
            "hist_point": history_fine,
        }
        cur = 0
        for name, block in arrays.items():
            self.blocks[name] = np.arange(cur, cur + block.shape[1])
            cur += block.shape[1]
        return np.hstack(list(arrays.values())).astype("float32")

    def view(self, name):
        history = name.startswith("history")
        ids = list(self.blocks["static"])
        if history:
            ids += list(self.blocks["history"])
        if name.endswith(("region", "full")):
            ids += list(self.blocks["region"])
            if history:
                ids += list(self.blocks["hist_region"])
        if name.endswith(("full", "point")):
            ids += list(self.blocks["point"])
            if history:
                ids += list(self.blocks["hist_point"])
        return np.array(ids)
