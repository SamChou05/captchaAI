"""Motion-game research controls with image-only observations."""

import math

import numpy as np


def locate(img, color):
    a, b, c = color
    y, x = np.where((img[..., 0] == a) & (img[..., 1] == b) & (img[..., 2] == c))
    if not x.size:
        raise ValueError(f"missing sprite {color}")
    return x, y


def hand(img):
    x, _ = locate(img, (232, 124, 52))
    return (x.min() + x.max() + 1) / 720


def signal(img):
    x, _ = locate(img[207:], (255, 240, 190))
    target = (x.min() + x.max() + 1) / 720
    x, _ = locate(img[140:200], (214, 152, 97))
    basket = (x.min() + x.max() + 1) / 720
    return target, basket


def load_position(img):
    x, y = locate(img, (146, 116, 88))
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    angle = math.atan(slope)
    x, y = locate(img, (220, 134, 91))
    displacement = (x.mean() + 0.5 - 180) * math.cos(angle) + (
        y.mean() + 0.5 - 150
    ) * math.sin(angle)
    return displacement / 360


class Player:
    def __init__(self, game, policy):
        self.game = game
        self.policy = policy
        self.start = 0.5

    def decide(self, t, frames, instruction):
        if self.policy == "fixed":
            return 0.5
        fn = getattr(self, self.game)
        p = fn(t, frames, self.policy == "predict")
        return float(np.clip(p, 0, 1))

    def handoff(self, t, frames, predict):
        current = hand(frames[-1])
        if not t:
            self.start = current
        if not predict or not t:
            return current
        return self.start + (current - self.start) * (4.14 if t == 24 else 2.3)

    def ferry(self, t, frames, predict):
        now = load_position(frames[-1])
        # The suspended load changes at window boundaries. Its current
        # weighted position predicts torque over the next window.
        return 0.5 - now * (1.4 if predict else 1.0)

    def signal(self, t, frames, predict):
        target, basket = signal(frames[-1])
        if t >= 48:
            return target if predict else basket
        if predict and t == 24 and abs(basket - 0.5) > abs(target - 0.5) + 0.07:
            return 0.5 + (target - 0.5) / 3
        return target
