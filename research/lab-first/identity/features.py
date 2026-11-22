"""Compare candidate appearance with its own original after five edits."""

from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def path(key):
    return Path("photos") / (key + ".jpg")


def unit(x):
    return x / np.linalg.norm(x)


def images(keys, x):
    return [
        cv2.resize(cv2.imread(str(path(k))), (x, x), interpolation=cv2.INTER_AREA)
        for k in keys
    ]


def sface(keys, models, arc=False):
    net = cv2.FaceRecognizerSF.create("sface_2.onnx", "")
    if arc:
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        sess = ort.InferenceSession(
            "arcface.onnx", opt, providers=["CPUExecutionProvider"]
        )

        def feature(im):
            b = cv2.dnn.blobFromImage(
                im, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
            )
            return sess.run(None, {sess.get_inputs()[0].name: b})[0]
    else:
        feature = net.feature

    def descriptor(image, landmarks):
        aligned = image if landmarks is None else net.alignCrop(image, landmarks)
        return unit(feature(aligned).ravel())

    detector = cv2.FaceDetectorYN.create("yunet.onnx", "", (320, 320), 0.5)
    desc = {}
    locs = {}
    for k in sorted(keys, key=lambda k: k in models):
        im = images([k], 320)[0]
        _, faces = detector.detect(im)
        best = None if faces is None else max(faces, key=lambda o: o[2] * o[3])
        locs[k] = best
        reference = locs.get(models.get(k, k))
        s = descriptor(im, best if best is not None else reference)
        other = descriptor(im, reference) if k in models and best is not None else s
        desc[k] = (s, other)
    out = {}
    for k in keys:
        if k not in models or models[k] not in desc:
            continue
        ref = models[k]
        a, b = desc[k]
        c = desc[ref][0]
        loc = locs[k]
        src = locs[ref]
        has = loc is not None and src is not None
        out[k] = {
            "sface": float(a @ c),
            "sface_original_align": float(b @ c),
            "face_detection": float(loc[-1]) if loc is not None else 0,
            "neg_alignment_displacement": -float(
                np.linalg.norm(src[4:-1] - loc[4:-1]) / 320
            )
            if has
            else -1,
        }
    if arc:
        out = {
            k: {"arc": v["sface"], "arc_original_align": v["sface_original_align"]}
            for k, v in out.items()
        }
    return out


def dino(keys, models):
    import timm
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(4)
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    model.load_state_dict(load_file("dino3.safetensors"))
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    mu = np.array(cfg["mean"], np.float32)
    scale = np.array(cfg["std"], np.float32)

    def pre(im):
        img = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
        return ((img[..., ::-1].astype(np.float32) / 255 - mu) / scale).transpose(
            2, 0, 1
        )

    desc = {}
    with torch.no_grad():
        for i in range(0, len(keys), 16):
            batch = keys[i : i + 16]
            raw = images(batch, 384)
            allx = np.stack(
                [pre(x) for image in raw for x in (image, image[74:310, 74:310])]
            )
            p = model.forward_features(torch.tensor(allx))
            cls = p[:, 0, :].numpy()
            patches = p[:, model.num_prefix_tokens :, :].numpy()
            global_feature = cls / (np.linalg.norm(cls, axis=-1, keepdims=True) + 1e-9)
            aligned = patches / (np.linalg.norm(patches, axis=-1, keepdims=True) + 1e-9)
            for j, k in enumerate(batch):
                desc[k] = (
                    global_feature[2 * j : 2 * j + 2],
                    aligned[2 * j : 2 * j + 2].astype(np.float16),
                )
    out = {}
    for k in keys:
        if k not in models or models[k] not in desc:
            continue
        p, q = desc[k]
        u, v = desc[models[k]]
        features = np.r_[np.sum(p * u, -1), (q.astype(np.float32) * v).sum(-1).mean(-1)]
        out[k] = dict(
            zip(
                ["dino", "dino_center", "dino_patch", "dino_patch_center"],
                map(float, features),
            )
        )
    return out


def rawscore(ref, test):
    a = ref.astype(np.float32) / 255
    b = test.astype(np.float32) / 255
    fn = lambda x: cv2.GaussianBlur(x, (7, 7), 1.0)
    l, m = fn(a), fn(b)
    var_a = fn(a * a) - l * l
    var_b = fn(b * b) - m * m
    cov = fn(a * b) - l * m
    s = ((2 * l * m + 0.0001) * (2 * cov + 0.0009)) / (
        (l * l + m * m + 0.0001) * (var_a + var_b + 0.0009)
    )
    u = a - a.mean()
    v = b - b.mean()
    out = {
        "mae": -np.abs(a - b).mean(),
        "ssim": s.mean(),
        "mean": b.mean(),
        "contrast": b.std(),
        "corr": (u * v).mean() / (a.std() * b.std() + 1e-6),
        "gradient": np.mean(np.abs(b - m)),
        "gradient_diff": -abs(np.mean(np.abs(a - l)) - np.mean(np.abs(b - m))),
    }
    return out


def pixel(keys, models):
    out = {}
    for k in keys:
        if k not in models or not path(models[k]).exists():
            continue
        a, b = images([models[k], k], 288)
        z = {}
        for roi, cut in [("whole", slice(0, 288)), ("center", slice(56, 232))]:
            aa, bb = a[cut, cut], b[cut, cut]
            for size in [32, 128]:
                small_a = cv2.resize(aa, (size, size), interpolation=cv2.INTER_AREA)
                small_b = cv2.resize(bb, (size, size), interpolation=cv2.INTER_AREA)
                z.update(
                    {
                        f"{name}_{roi}_{size}": float(v)
                        for name, v in rawscore(small_a, small_b).items()
                    }
                )
        out[k] = z
    return out
