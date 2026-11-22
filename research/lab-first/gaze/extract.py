"""Optional CPU/MPS feature rebuild from pinned public assets in GAZE_CACHE."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source import ROOT, ensure_sources, load, rows


def photos():
    import pyarrow.parquet as pq

    path = Path("sources/complete.parquet")
    with path.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "f21c1b3e40f8008adf47df5d58c18bf6a2420f5743083dc385edc13360a07ce0"
        )
    d = Path("photos")
    d.mkdir(exist_ok=True)
    meta = {int(x["Stimulus_ID"]): x for x in rows("default.csv")}
    table = pq.ParquetFile(path)
    for g in range(2):
        for r in table.read_row_group(g).to_pylist():
            if r["site"] == "Site0":
                i = r["stimulus_id"]
                for a, b in [
                    ("candidates", "Candidates"),
                    ("actor", "Actor"),
                    ("angle", "Angle"),
                    ("label", "label"),
                ]:
                    assert r[a] == meta[i][b]
                (d / f"{i:04}.png").write_bytes(r["image"]["bytes"])


def measure(result):
    pts = np.array([[p.x, p.y] for p in result.face_landmarks[0]])
    matrix = np.array(result.facial_transformation_matrixes[0])[:3, :3]
    features = list(matrix.ravel())
    eyes = []
    for left, right, upper, lower, iris in [
        (33, 133, 159, 145, 468),
        (362, 263, 386, 374, 473),
    ]:
        width = pts[right] - pts[left]
        distance = np.linalg.norm(width)
        axis = width / distance
        vaxis = np.array([-axis[1], axis[0]])
        delta = (pts[iris] - 0.5 * (pts[left] + pts[right])) / distance
        aperture = (pts[lower] - pts[upper]) @ vaxis / distance
        eyes.append([delta @ axis, delta @ vaxis, aperture])
    features.extend(np.ravel(eyes))
    return np.array(features)


def faces():
    import cv2
    import mediapipe as mp
    import torch
    from PIL import Image
    from torchvision import transforms as T

    p = Path("sources/UniGaze-main/unigaze")
    sys.path.insert(0, str(p.resolve()))
    from gazelib.gaze.normalize import estimateHeadPose, normalize
    from gazelib.label_transform import get_face_center_by_nose
    from unigaze.loader import MODEL_INDEX, build_unigaze_model

    face = np.loadtxt(p / "data/face_model.txt")
    facemodel = face[[20, 23, 26, 29, 15, 19]].reshape(6, 1, 3)
    camera = np.array([[1792, 0, 224], [0, 1792, 224], [0, 0, 1]], float)
    tf = T.Compose(
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    points_found = {}

    def batches():
        base = mp.tasks.BaseOptions(model_asset_path="sources/landmark.task")
        spec = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base,
            num_faces=1,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.2,
            min_face_presence_confidence=0.2,
        )
        metadata = list(rows("default.csv"))[:907]
        with mp.tasks.vision.FaceLandmarker.create_from_options(spec) as detector:
            for item, row in enumerate(metadata):
                im = Image.open(f"photos/{item:04}.png").convert("RGB")
                x0, y0, x1, y1 = [
                    float(row["face_" + k]) * 448
                    for k in ("x_min", "y_min", "x_max", "y_max")
                ]
                cx = (x0 + x1) * 0.5
                cy = (y0 + y1) * 0.5
                side = max(x1 - x0, y1 - y0)
                box = im.crop(
                    tuple(
                        int(v)
                        for v in [
                            cx - side * 0.48,
                            cy - side * 0.48,
                            cx + side * 0.48,
                            cy + side * 0.48,
                        ]
                    )
                ).resize((224, 224))
                crop = box
                for scale in [1.6, 2.0, 2.5]:
                    radius = side * scale / 2
                    x, y, u, v = [
                        int(v)
                        for v in [cx - radius, cy - radius, cx + radius, cy + radius]
                    ]
                    big = im.crop((x, y, u, v)).resize((256, 256))
                    found = detector.detect(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(big))
                    )
                    if not found.face_landmarks:
                        continue
                    points_found[str(item)] = measure(found)
                    points = np.array(
                        [
                            np.array([l.x * (u - x) + x, l.y * (v - y) + y])
                            for l in found.face_landmarks[0]
                        ]
                    )
                    landmarks = points[[33, 133, 362, 263, 98, 327]]
                    try:
                        rot, trans = estimateHeadPose(
                            landmarks.reshape(6, 1, 2),
                            facemodel,
                            camera,
                            np.zeros((1, 5)),
                        )
                        center, _ = get_face_center_by_nose(
                            hR=cv2.Rodrigues(rot)[0], ht=trans, face_model_load=face
                        )
                        if center[2].item() > 0:
                            crop = normalize(
                                np.array(im),
                                landmarks,
                                960,
                                600,
                                (224, 224),
                                center,
                                rot,
                                trans,
                                camera,
                            )[0]
                    except cv2.error:
                        pass
                    break
                yield tf(crop), tf(box)

    @torch.inference_mode()
    def run(size):
        name = f"unigaze_{size}_joint"
        model = build_unigaze_model(MODEL_INDEX[name]["builder"])
        model.load_unigaze_weights("sources/" + name + ".safetensors")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(device).half().eval()
        out = []
        buf = []
        for num, views in enumerate(batches()):
            buf.extend(views)
            if len(buf) >= 8 or num == 906:
                pred = model(torch.stack(buf).half().to(device))["pred_gaze"]
                out.append(pred.float().cpu().numpy().reshape(-1, 4))
                buf = []
                if num % 100 == 99:
                    print(num + 1, flush=True)
        z = np.concatenate(out)
        assert z.shape == (907, 4) and np.isfinite(z).all()
        np.save(size + ".npy", z)

    run("h14")
    np.savez("landmarks.npz", **points_found)


def heat():
    import torch

    here = Path("sources").resolve()
    sys.path.insert(0, str(here / "gazelle-main"))
    from gazelle.model import get_gazelle_model

    orig = torch.hub.load
    weights = os.environ.get("BACKBONE", here / "dinov2_vitb14_pretrain.pth")

    def backbone(repo, name, *args, **kw):
        m = orig(str(here / "dinov2-main"), name, source="local", pretrained=False)
        m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return m

    torch.hub.load = backbone
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, tfm = get_gazelle_model("gazelle_dinov2_vitb14")
    model.load_gazelle_state_dict(
        torch.load(here / "gaze_b.pt", map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    data = list(rows("default.csv"))[:907]
    heat = []
    with torch.inference_mode():
        for start in range(0, len(data), 4):
            images = []
            boxes = []
            for row in data[start : start + 4]:
                i = int(row["Stimulus_ID"])
                with Image.open(f"photos/{i:04}.png") as im:
                    images.append(tfm(im.convert("RGB")))
                box = [
                    float(row["face_" + key])
                    for key in ("x_min", "y_min", "x_max", "y_max")
                ]
                boxes.append([box])
            pred = model({"images": torch.stack(images).to(device), "bboxes": boxes})
            heat.extend(torch.cat(pred["heatmap"]).cpu().numpy().astype("float16"))
    np.save("heatmaps.npy", np.stack(heat))


def pack():
    d = load()
    ids = d["ids"]
    n = len(ids)
    eye = np.zeros((n, 15))
    with np.load(ROOT / "landmarks.npz") as z:
        for t, g in enumerate(ids):
            if str(g) in z:
                eye[t] = z[str(g)]
    u = np.load(ROOT / "h14.npy")[ids]
    h = np.load(ROOT / "heatmaps.npy")[ids].astype("float32")
    i, j = np.where(d["mask"])
    a = d["xy"][i, j]
    yy, xx = np.unravel_index(h.reshape(n, -1).argmax(axis=1), (64, 64))
    target = np.stack([xx, yy], axis=-1) / 64
    xx, yy = np.meshgrid(np.arange(64) / 64, np.arange(64) / 64)
    kern = np.exp(
        -((xx - a[:, 0, None, None]) ** 2 + (yy - a[:, 1, None, None]) ** 2) / 0.02
    )
    local = (h[i] * kern).sum((1, 2)) / h[i].sum((1, 2)).clip(0.001)
    heat = np.column_stack(
        [target[i] - a, np.linalg.norm(target[i] - a, axis=-1), local]
    )
    np.savez_compressed(ROOT / "rebuilt.npz", ids=ids, heat=heat, eye=eye, uni=u)


if __name__ == "__main__":
    ensure_sources()
    os.chdir(ROOT)
    {"photos": photos, "faces": faces, "heat": heat, "pack": pack}[sys.argv[1]]()
