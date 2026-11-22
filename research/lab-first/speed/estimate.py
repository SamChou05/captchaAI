"""Portable adapter for the authors' VideoMAEv2 playback-speed estimator."""

from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "cache/model"


def attention(self, x):
    b, n, c = x.shape
    bias = torch.cat([self.q_bias, torch.zeros_like(self.v_bias), self.v_bias])
    projected = F.linear(x, self.qkv.weight, bias)
    q, k, v = (
        projected.reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    )
    out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
    return self.proj(out.transpose(1, 2).reshape(b, n, c))


def decode(file):
    imgs = []
    with av.open(str(file)) as c:
        stream = c.streams.video[0]
        stream.thread_count = 2
        fps = float(stream.average_rate)
        for frame in c.decode(stream):
            rgb = frame.to_rgb().to_ndarray()
            img = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            imgs.append(img)
    return np.stack(imgs), fps


def motion(array, fps):
    # Measure at common temporal lag, approximately 133 ms.
    lag = max(1, round(fps / 7.5))
    starts = np.linspace(0, len(array) - lag - 1, min(24, len(array) - lag)).astype(int)
    vals = []

    def gray(frame):
        return cv2.cvtColor(
            cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )

    for j in starts:
        a, b = gray(array[j]), gray(array[j + lag])
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=-1) * fps / lag
        vals.append(
            [
                mag.mean(),
                np.sqrt((mag**2).mean()),
                np.mean(abs(a.astype(float) - b)) / 255,
            ]
        )
    return dict(
        zip(
            ["flow_mean", "flow_rms", "pixel_change"],
            np.mean(vals, axis=0),
            strict=True,
        )
    )


def norm(x):
    return (
        x - torch.tensor([0.485, 0.456, 0.406])[:, None, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None, None]


def approximate(path):
    ary, fps = decode(path)
    x = torch.from_numpy(ary).permute(3, 0, 1, 2).float() / 255
    return {"fps": fps, "pixel_values": norm(x)}, motion(ary, fps)
