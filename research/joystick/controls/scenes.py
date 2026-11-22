"""Static miniature sets built from colored 3D triangles."""

import itertools
import math
import random
from math import cos, pi, sin

TAU = 2 * pi
wood = "b97149"
clay = "e07c54"
brass = "f2c66c"
ink = "29485a"
cream = "fff0cd"
leaves = ["308374", "388e70", "67a95b", "93b656", "23716a", "b0bf64"]


def rgb(c):
    if isinstance(c, str):
        return tuple(int(c[j : j + 2], 16) for j in (0, 2, 4))
    return c


def mix(a, b, t):
    return tuple(u * (1 - t) + v * t for u, v in zip(rgb(a), rgb(b)))


def lit(c, b):
    return tuple(x * b for x in rgb(c))


class Set:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.tri = []
        self.height = 1.4

    def poly(self, pts, c, b=1):
        color = lit(c, b)
        for i in range(1, len(pts) - 1):
            self.tri.append((*pts[0], *pts[i], *pts[i + 1], *color))

    def box(self, x, y, z, w, h, d, c):
        # center x,z; bottom at y
        p = [
            (x + i * w / 2, y + j * h, z + k * d / 2)
            for j in (0, 1)
            for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        for idx, b in [
            ((0, 1, 5, 4), 0.94),
            ((1, 2, 6, 5), 0.72),
            ((2, 3, 7, 6), 0.82),
            ((3, 0, 4, 7), 1.06),
            ((4, 5, 6, 7), 1.12),
            ((0, 1, 2, 3), 0.69),
        ]:
            self.poly([p[i] for i in idx], c, b)

    def cone(self, x, y, z, r1, r2, h, c, n=10):
        lo = [
            (x + cos(i * TAU / n) * r1, y, z + sin(i * TAU / n) * r1) for i in range(n)
        ]
        hi = [
            (x + cos(i * TAU / n) * r2, y + h, z + sin(i * TAU / n) * r2)
            for i in range(n)
        ]
        for i in range(n):
            j = (i + 1) % n
            a = (i + 0.5) * TAU / n
            f = 0.86 - 0.16 * cos(a) - 0.09 * sin(a) + 0.17 * (r1 - r2) / max(h, 0.04)
            self.poly([lo[i], lo[j], hi[j], hi[i]], c, min(1.17, max(0.6, f)))
        self.poly(hi, c, 1.1)
        self.poly(lo, c, 0.67)

    def globe(self, x, y, z, r, c, n=8, stretch=1):
        rings = [
            (0, 0.03),
            (0.17, 0.72),
            (0.42, 1),
            (0.68, 0.92),
            (0.88, 0.62),
            (1, 0.03),
        ]
        for (a, b), (d, e) in itertools.pairwise(rings):
            self.cone(
                x,
                y + 2 * r * stretch * a,
                z,
                b * r,
                e * r,
                2 * r * stretch * (d - a),
                c,
                n,
            )

    def base(self, color="edcb94", joint="cbad80", tile=1):
        self.floor = color
        self.box(0, -0.15, 5, 16, 0.14, 20, joint)
        for i in range(-6, 7):
            for k in range(-2, 14):
                x, z = i * tile, k * tile
                self.poly(
                    [
                        (x, 0, z),
                        (x + tile - 0.012, 0, z),
                        (x + tile - 0.012, 0, z + tile - 0.012),
                        (x, 0, z + tile - 0.012),
                    ],
                    color,
                    self.r.uniform(0.97, 1.025),
                )

    def shadow(self, x, y, z, r, color=None):
        color = color or self.floor
        for i, (sc, b) in enumerate([(1.45, 0.90), (1.12, 0.80), (0.83, 0.68)]):
            self.poly(
                [
                    (
                        x + 0.18 * r + sc * r * cos(a * TAU / 16),
                        y + 0.002 + i * 0.001,
                        z + sc * r * 0.74 * sin(a * TAU / 16),
                    )
                    for a in range(16)
                ],
                color,
                b,
            )

    def pot(self, x, y, z, size, c=clay):
        r = 0.27 * size
        self.cone(x, y, z, 0.72 * r, r, 0.42 * size, c)
        self.cone(x, y + 0.38 * size, z, r * 1.08, r * 1.08, 0.09 * size, c)
        self.cone(x, y + 0.471 * size, z, r * 0.9, r * 0.9, 0.005, "724535")
        return y + 0.49 * size

    def plant(self, x, y, z, s, c=clay, flowers=False):
        top = self.pot(x, y, z, s, c)
        for k in range(12):
            ang = k * 2.4 + self.r.uniform(-0.22, 0.22)
            spread = s * self.r.uniform(0.23, 0.61) * (1 if k < 9 else 0.45)
            height = s * self.r.uniform(0.34, 0.98) * (1 if k < 9 else 1.3)
            dx, dz = cos(ang), sin(ang)
            p = (x, top - 0.05 * s, z)
            mx, my, mz = (
                x + 0.5 * spread * dx,
                top + height * 0.7,
                z + 0.5 * spread * dz,
            )
            tip = (x + spread * dx, top + height, z + spread * dz)
            wedge = s * self.r.uniform(0.06, 0.125)
            a = (mx - wedge * dz, my, mz + wedge * dx)
            b = (mx + wedge * dz, my, mz - wedge * dx)
            mid = (mx + 0.03 * s * dx, my + 0.046 * s, mz + 0.03 * s * dz)
            col = leaves[k % 6]
            self.poly([p, a, mid], col, 1.08)
            self.poly([a, tip, mid], col, 1.08)
            self.poly([p, b, mid], col, 0.82)
            self.poly([b, tip, mid], col, 0.82)
        if flowers:
            for dx in [-0.15, 0.11]:
                y2 = top + s * (1.03 + dx)
                self.cone(
                    x + dx * s, top, z, 0.014 * s, 0.011 * s, y2 - top, "57875d", 6
                )
                self.cone(x + dx * s, y2, z, 0.04 * s, 0.1 * s, 0.16 * s, "ffb144", 7)

    def table(self, x, z, w, d, h, c=wood):
        for a in (-1, 1):
            for b in (-1, 1):
                self.box(
                    x + a * (w / 2 - 0.07),
                    0,
                    z + b * (d / 2 - 0.07),
                    0.105,
                    h - 0.09,
                    0.105,
                    lit(c, 0.78),
                )
        self.box(x, h - 0.1, z, w, 0.1, d, c)

    def hills(self, z=13):
        self.box(0, -2, z + 2, 35, 12, 0.1, "bfe8e5")
        for layer, shade in enumerate(["aac6bc", "88b6a4", "70a391"]):
            for i in range(-5, 6):
                x = i * 3 + self.r.uniform(-1, 1)
                h = self.r.uniform(1.2, 3.9) - layer * 0.65
                self.poly(
                    [
                        (x - 4, -0.8, z - layer * 0.3),
                        (x, h, z - layer * 0.3),
                        (x + 4, -0.8, z - layer * 0.3),
                    ],
                    shade,
                )

    def save(self, path):
        with path.open("w") as f:
            for t in self.tri:
                f.write(" ".join(f"{v:.6f}" for v in t) + "\n")


def fern_house():
    s = Set(113)
    s.base("f1d5a8", "d9bb92")
    s.hills()
    rib = "437c77"
    s.box(0, 0, 8.9, 8, 0.63, 0.14, "87aa92")
    for x in [-3.3, -2.2, -1.1, 0, 1.1, 2.2, 3.3]:
        s.box(x, 0.55, 8.8, 0.06, 4, 0.07, rib)
    for h in [0.65, 2.25, 3.9]:
        s.box(0, h, 8.8, 8, 0.045, 0.075, rib)
    for side in (-1, 1):
        s.box(side * 3.4, 0, 4, 0.12, 0.68, 11, "94b79a")
        for z in [1.3, 3.8, 6.3, 8.8]:
            s.box(side * 3.35, 0, z, 0.10, 3.8, 0.10, rib)
            s.box(0, 3.76, z, 6.8, 0.08, 0.085, rib)
        s.box(side * 3.35, 2.25, 4, 0.065, 0.055, 10, rib)
    for x, z, w, d, h in [
        (-1.65, 4.1, 1, 3.1, 0.82),
        (1.67, 4.8, 0.95, 3.0, 0.62),
        (0.12, 7.5, 2.5, 0.83, 0.75),
    ]:
        s.table(x, z, w, d, h)
        for i in range(3):
            xx = x + (i - 1) * 0.78 if w > 2 else x + s.r.uniform(-0.14, 0.14)
            zz = z if w > 2 else z + i - 1
            height = s.r.uniform(0.58, 1.08)
            s.shadow(xx, h, zz, 0.24, lit(wood, 1.12))
            s.plant(xx, h, zz, height, [clay, "dfac68", "55a49a"][i], i == 1)
    for x, z, n in [
        (1.34, 2.3, 1.18),
        (-2.4, 7.2, 1.8),
        (2.6, 7.8, 1.7),
        (-1.95, 2.3, 1.55),
    ]:
        s.shadow(x, 0, z, 0.42)
        s.plant(x, 0, z, n)
    return s


# Objects standing upright, with their decorated faces in the x/y plane.
def disk(s, x, y, z, r, c, n=28):
    s.poly(
        [(x + r * cos(TAU * i / n), y + r * sin(TAU * i / n), z) for i in range(n)], c
    )


def mark(s, x, y, z, dx, dy, w, c):
    norm = math.hypot(dx, dy)
    ox, oy = -dy * w / (2 * norm), dx * w / (2 * norm)
    s.poly(
        [
            (x + ox, y + oy, z),
            (x - ox, y - oy, z),
            (x + dx - ox, y + dy - oy, z),
            (x + dx + ox, y + dy + oy, z),
        ],
        c,
    )


def window(s, x, y, z, w, h, trim=wood):
    s.box(x, y, z, w, h, 0.06, trim)
    s.box(x, y + 0.055, z - 0.05, w - 0.12, h - 0.11, 0.04, "e6f9e2")
    s.box(x, y, z - 0.085, 0.045, h, 0.05, trim)
    s.box(x, y + h * 0.65, z - 0.085, w, 0.05, 0.05, trim)
    s.box(x, y - 0.06, z - 0.13, w + 0.17, 0.07, 0.28, trim)


def walls(s, color, trim, z=9):
    s.box(0, 0, z, 9, 5, 0.15, color)
    s.box(0, 0, z - 0.07, 9, 0.9, 0.09, trim)
    for side in (-1, 1):
        s.box(side * 4.5, 0, z / 2, 0.15, 4.8, z + 2, color)
        s.box(side * 4.42, 0, z / 2, 0.09, 0.9, z + 2, trim)
    for zz in [2, 5, 8]:
        s.box(0, 4, zz, 9, 0.22, 0.18, trim)


def crate(s, x, y, z, w=0.79, d=0.67, h=0.45, c="cf905a"):
    s.box(x, y, z, w * 0.97, h * 0.86, d * 0.97, lit(c, 0.74))
    for i in range(3):
        s.box(x, y + h * i / 3, z, w, h * 0.27, d, c)
    for a in [-1, 1]:
        s.box(x + a * w * 0.41, y, z - d * 0.51, 0.06, h, 0.03, lit(c, 1.13))


def awning(s, x, y, z, w, d, col):
    stripes = 9
    for k in range(stripes):
        a = x - w / 2 + k * w / stripes
        b = a + w / stripes
        c = col if k % 2 == 0 else cream
        s.poly([(a, y, z), (b, y, z), (b, y + 0.47, z + d), (a, y + 0.47, z + d)], c)
        s.poly(
            [
                (a, y, z),
                (b, y, z),
                (b, y - 0.16, z),
                ((a + b) / 2, y - 0.22, z),
                (a, y - 0.16, z),
            ],
            c,
            0.90,
        )
    for xx in (x - w * 0.46, x + w * 0.46):
        s.box(xx, 0, z + 0.08, 0.05, y, 0.05, wood)


def lamp(s, x, y, z, c):
    s.cone(x, y + 0.32, z, 0.015, 0.015, 2.4, ink, 6)
    s.cone(x, y, z, 0.29, 0.073, 0.33, c, 12)
    s.globe(x, y - 0.08, z, 0.10, "fff1a5")


def citrus_arcade():
    s = Set(236)
    s.height = 1.48
    s.base("e7c8a4", "d0ae8a", 0.84)
    s.hills(15)
    for x, h, col in [(-3, 4.8, "e6aa87"), (0.65, 5.6, "ffcf94"), (3.6, 4.4, "cf9576")]:
        s.box(x, 0, 10.7, 3.3, h, 1.3, col)
        for i in [-1, 1]:
            window(s, x + i * 0.84, 3.06, 9.99, 0.78, 1.15, "648287")
        s.box(x, 0, 9.98, 1.4, 2.43, 0.10, "3d6874")
        s.box(x, 1.30, 9.90, 1.23, 0.8, 0.065, "98bdba")
    for x, z, col in [
        (-2.05, 3.2, "e46450"),
        (2.1, 4.16, "339f98"),
        (-2.7, 6.5, "efb853"),
        (0.7, 8, "e97550"),
    ]:
        awning(s, x, 2.38, z, 2.42, 1.75, col)
        s.box(x, 0, z + 0.62, 2.25, 0.71, 0.86, col)
        for j, pigment in enumerate(["f6932d", "9db951", "dc5144"]):
            cx = x + (j - 1) * 0.72
            crate(s, cx, 0.71, z + 0.54, 0.72, 0.75, 0.22)
            for layer in (0, 1):
                for a in range(4 - layer):
                    for b in range(2):
                        xx = cx + (a - (3 - layer) / 2) * 0.155
                        zz = z + 0.54 + (b - 0.5) * 0.17 + layer * 0.02
                        s.globe(
                            xx,
                            0.89 + layer * 0.12,
                            zz,
                            0.087,
                            lit(pigment, s.r.uniform(0.9, 1.08)),
                            5,
                        )
    crate(s, 0.93, 0, 3.22, 0.66, 0.7, 0.4)
    crate(s, 0.90, 0.42, 3.23, 0.64, 0.7, 0.4)
    for t in range(13):
        x = -4.2 + 0.65 * t
        y = 3.15 + 0.04 * x * x
        s.poly(
            [(x, y, 7.5), (x + 0.40, y, 7.5), (x + 0.25, y - 0.35, 7.5)],
            ["e86954", "d7ae49", "538e91"][t % 3],
        )
    return s


book_colors = ["ab6046", "58918a", "c69245", "3d6474", "e5c7a0", "7a5766"]


def bookcase(s, x, z, w, h):
    s.box(x, 0, z + 0.23, w, h, 0.09, "644c4c")
    for a in (-1, 1):
        s.box(x + a * w * 0.5, 0, z, 0.09, h, 0.57, "955838")
    for i in range(5):
        y = 0.10 + h * i / 5
        s.box(x, y, z, w, 0.064, 0.58, wood)
        cursor = x - w * 0.46
        while cursor < x + w * 0.42:
            bw = s.r.uniform(0.082, 0.16)
            bh = s.r.uniform(0.28, 0.49)
            c = s.r.choice(book_colors)
            s.box(cursor + bw / 2, y + 0.064, z, bw, bh, 0.36, c)
            if s.r.random() < 0.62:
                s.box(
                    cursor + bw / 2, y + 0.12, z - 0.184, bw * 0.68, 0.014, 0.01, brass
                )
            cursor += bw + 0.013


def atlas_room():
    s = Set(114)
    s.height = 1.36
    s.base("c69168", "ad7b59")
    walls(s, "739494", "44666c")
    for x, z, w, h in [
        (-2.6, 8.4, 3, 3.2),
        (2.45, 8.4, 2.8, 3.2),
        (-2.65, 4.5, 1.85, 2.9),
        (-3.05, 6.3, 1.9, 2.9),
    ]:
        bookcase(s, x, z, w, h)
    window(s, 0, 1, 8.83, 1.68, 2.4)
    s.box(0, 0.007, 5.8, 2.3, 0.014, 3.85, "c46050")
    s.box(0, 0.024, 5.8, 2.05, 0.007, 3.6, "e89768")
    s.box(0, 0.035, 5.8, 1.9, 0.008, 3.44, "a7574b")
    s.table(1.35, 3.62, 1.83, 1.13, 0.92)
    x, z = 1.39, 3.55
    s.cone(x, 0.93, z, 0.31, 0.22, 0.08, wood)
    s.cone(x, 1.01, z, 0.06, 0.06, 0.26, brass)
    disk(s, x, 1.57, z + 0.02, 0.45, brass)
    s.globe(x, 1.19, z, 0.38, "4d98a4", 15)
    for dx, dy in [
        (-0.13, 0.10),
        (-0.075, 0.03),
        (-0.04, -0.04),
        (0.17, 0.09),
        (0.14, -0.075),
    ]:
        s.globe(x + dx, 1.52 + dy, z - 0.31, 0.09, "aab971", 5, 0.76)
    for i, c in enumerate(book_colors[:4]):
        s.box(0.76, 0.93 + i * 0.052, 3.36, 0.43, 0.049, 0.28, c)
    lamp(s, -0.34, 2.75, 5.8, "edac5e")
    s.plant(-0.96, 0, 6.93, 1.15)
    return s


def vase(s, x, y, z, size, shade, style=0):
    profiles = [
        [(0, 0.2), (0.12, 0.28), (0.43, 0.34), (0.66, 0.27), (0.8, 0.125), (1, 0.13)],
        [(0, 0.25), (0.15, 0.31), (0.64, 0.3), (0.80, 0.23), (1, 0.30)],
        [(0, 0.19), (0.15, 0.21), (0.3, 0.36), (0.57, 0.39), (0.82, 0.22), (1, 0.15)],
    ]
    r = profiles[style % 3]
    for i, ((a, b), (d, e)) in enumerate(itertools.pairwise(r)):
        s.cone(
            x,
            y + a * size,
            z,
            b * size,
            e * size,
            size * (d - a),
            shade if i else mix(shade, clay, 0.48),
            12,
        )
        if i == 2:
            s.cone(
                x,
                y + (a + 0.01) * size,
                z,
                b * size + 0.005,
                (b + (e - b) * 0.14) * size + 0.008,
                0.034 * size,
                cream,
                12,
            )
    s.cone(
        x,
        y + size,
        z,
        r[-1][1] * size * 1.09,
        r[-1][1] * size * 1.09,
        0.022 * size,
        shade,
        12,
    )
    s.cone(
        x,
        y + size * 1.023,
        z,
        r[-1][1] * size * 0.88,
        r[-1][1] * size * 0.88,
        0.001,
        lit(shade, 0.64),
        12,
    )


def kiln_workshop():
    s = Set(454)
    s.height = 1.27
    s.base("eac69f", "ceac8a", 0.77)
    walls(s, "f5ddbe", "c37257", 7.4)
    window(s, -2.3, 1.1, 7.24, 2.07, 2.15, "769694")
    colors = ["e58159", "5da69f", "506480", "f2b05c", "c96452"]
    for i in range(3):
        y = 0.74 + i * 0.87
        s.box(1.4, y, 6.91, 4.27, 0.088, 0.63, wood)
        for j in range(7):
            vase(
                s,
                -0.4 + 0.58 * j,
                y + 0.09,
                6.91,
                s.r.uniform(0.35, 0.72),
                colors[(j + i) % 5],
                j,
            )
    s.table(-1.48, 3.91, 2.12, 0.99, 0.81)
    for j in range(3):
        vase(s, -2.05 + 0.56 * j, 0.82, 3.85, [0.72, 0.55, 0.44][j], colors[j], j)
    # Throwing wheel and freshly glazed pot
    s.cone(0.88, 0, 3.39, 0.41, 0.23, 0.78, "4f8086")
    s.cone(0.88, 0.78, 3.39, 0.57, 0.57, 0.07, "739592")
    s.cone(0.88, 0.85, 3.39, 0.40, 0.40, 0.035, "dad8bc")
    vase(s, 0.88, 0.89, 3.39, 0.86, "d57653", 2)
    s.plant(-3.3, 0, 6.22, 1.5)
    lamp(s, 0.2, 2.49, 5.7, "4c7782")
    return s


def sail(s, x, z, size, color):
    y = -0.15
    s.cone(x, y, z, 0.38 * size, 0.59 * size, 0.29 * size, "376481", 9)
    s.cone(x, y + 0.1 * size, z, 0.022 * size, 0.017 * size, 2.32 * size, wood)
    s.poly(
        [
            (x - 0.045 * size, y + 0.44 * size, z),
            (x - 0.045 * size, y + 2.2 * size, z),
            (x - 0.73 * size, y + 0.5 * size, z),
        ],
        cream,
    )
    s.poly(
        [
            (x + 0.032 * size, y + 0.46 * size, z),
            (x + 0.033 * size, y + 1.77 * size, z),
            (x + 0.57 * size, y + 0.39 * size, z),
        ],
        color,
    )


def tidal_quay():
    s = Set(275)
    s.height = 1.16
    s.hills(22)
    s.box(0, -0.27, 10, 45, 0.11, 32, "62aeb7")
    for i in range(140):
        x, z = s.r.uniform(-12, 12), s.r.uniform(2, 20)
        s.poly(
            [
                (x, -0.154, z),
                (x + 0.68, -0.154, z + 0.03),
                (x + 0.26, -0.154, z + 0.14),
            ],
            s.r.choice(["a1d5d6", "89c4ca"]),
        )
    for i in range(23):
        s.box(
            0,
            -0.10,
            i * 0.31,
            2.35,
            0.13,
            0.299,
            lit("dba16c", s.r.uniform(0.92, 1.07)),
        )
    for x in [-1.12, 1.12]:
        for z in [2, 4, 6.48]:
            s.cone(x, -0.21, z, 0.10, 0.105, 1.16, wood)
            s.cone(x, 0.8, z, 0.11, 0.11, 0.074, "fae3bb")
    x, z = -2.1, 11
    s.cone(x, -0.20, z, 2.3, 1.5, 0.45, "939fa0", 9)
    for i in range(5):
        s.cone(
            x,
            0.24 + i * 0.6,
            z,
            0.54 - 0.03 * i,
            0.51 - 0.03 * i,
            0.60,
            "e46651" if i % 2 == 1 else cream,
            14,
        )
    s.cone(x, 3.24, z, 0.68, 0.68, 0.11, ink)
    s.cone(x, 3.35, z, 0.35, 0.35, 0.58, "f7c56b")
    for dx in [-0.31, 0, 0.31]:
        s.box(x + dx, 3.34, z - 0.24, 0.04, 0.63, 0.04, ink)
    s.cone(x, 3.94, z, 0.57, 0.04, 0.42, "c75846")
    s.box(x, 0.25, z - 0.5, 0.30, 0.63, 0.09, ink)
    sail(s, 2.05, 6.9, 1.29, "ef765c")
    sail(s, 4.65, 12.3, 1.15, "f8bc64")
    crate(s, -0.60, 0.032, 5.2, 0.68, 0.68, 0.58)
    s.cone(0.63, 0.036, 3.60, 0.19, 0.23, 0.43, "4d909c")
    return s


def pine(s, x, z, h):
    s.cone(x, 0, z, 0.10, 0.085, h * 0.6, "775a50")
    for y, r, top in [(0.13, 0.19, 0.64), (0.35, 0.155, 0.81), (0.58, 0.114, 1)]:
        s.cone(x, y * h, z, h * r, 0, (top - y) * h, "417676", 7)
        s.cone(
            x,
            (y + 0.075) * h,
            z,
            h * r * 0.89,
            0.009,
            (top - y - 0.07) * h,
            "e7f1ec",
            7,
        )


def winter_post():
    s = Set(424)
    s.box(0, -0.13, 10, 50, 0.13, 28, "d9e8ef")
    s.box(0, 0, 20, 44, 14, 0.10, "bbdceb")
    for i in range(-4, 5):
        x = i * 3.64
        h = s.r.uniform(3, 6.3)
        s.poly([(x - 4, 0, 18), (x, h, 18), (x + 4, 0, 18)], "8ba9bd")
        s.poly(
            [(x - 1.4, h * 0.65, 17.98), (x, h, 17.98), (x + 1.4, h * 0.65, 17.98)],
            "edf3f1",
        )
    x, z = 0.62, 7.8
    for k in range(12):
        s.box(x, k * 0.185, z + 1.3, 3.3, 0.18, 2.61, ["ba6f50", "c8845e"][k % 2])
    s.poly([(x - 1.7, 2.19, z), (x, 3.69, z), (x + 1.7, 2.19, z)], "995641")
    s.box(x - 0.58, 0, z - 0.07, 0.83, 1.85, 0.15, "376475")
    disk(s, x - 0.31, 0.83, z - 0.16, 0.054, brass)
    window(s, x + 0.79, 0.92, z - 0.095, 0.85, 0.82)
    for sign in (1, -1):
        s.poly(
            [
                (x, 3.74, z - 0.34),
                (x + 1.99 * sign, 2.01, z - 0.34),
                (x + 1.99 * sign, 2.01, z + 2.8),
                (x, 3.74, z + 2.8),
            ],
            "f2f7fa",
        )
        mark(s, x, 3.73, z - 0.36, sign * 1.98, -1.72, 0.17, "fff7e4")
    s.box(x + 1.04, 2.74, z + 0.61, 0.34, 1.17, 0.32, "9c6972")
    for a, b, h in [
        (-2.58, 6.7, 3.68),
        (2.44, 4.2, 3.38),
        (-2.04, 3.14, 3.32),
        (3.75, 9, 4.1),
        (-1.7, 9, 2.95),
    ]:
        pine(s, a, b, h)
    for i in range(12):
        s.cone(
            -0.17 + 0.31 * (i % 2),
            0.002,
            2.4 + 0.39 * i,
            0.11,
            0.09,
            0.014,
            "afc6d1",
            7,
        )
    # Red post box in the snow
    s.box(-1.04, 0, 3.59, 0.11, 1.03, 0.13, "634d48")
    s.box(-1.04, 1, 3.56, 0.44, 0.35, 0.48, "db594a")
    s.box(-1.04, 1.36, 3.57, 0.46, 0.056, 0.5, "f6f4ed")
    s.box(-1.04, 1.21, 3.308, 0.27, 0.035, 0.014, "593e47")
    return s


def clock(s, x, y, z, r, body, face, minute, hour):
    disk(s, x, y, z, r, lit(body, 0.64))
    disk(s, x, y, z - 0.036, r, body)
    disk(s, x, y, z - 0.045, r * 0.83, "954f43")
    disk(s, x, y, z - 0.048, r * 0.78, face)
    for k in range(12):
        a = TAU * k / 12
        l = 0.095 if k % 3 == 0 else 0.054
        mark(
            s,
            x + 0.69 * r * sin(a),
            y + 0.69 * r * cos(a),
            z - 0.05,
            -l * r * sin(a),
            -l * r * cos(a),
            0.033 * r,
            ink,
        )
    for a, n, w in [(minute, 0.54, 0.05), (hour, 0.35, 0.086)]:
        mark(s, x, y, z - 0.052, n * r * sin(a), n * r * cos(a), r * w, ink)
    disk(s, x, y, z - 0.06, 0.084 * r, "cd6048", 10)


def clock_gallery():
    s = Set(754)
    s.height = 2.8
    # Minimal depth spread, shallow clock cases project just beyond the wall.
    s.box(0, -2, 5.65, 14, 11, 0.1, "41656c")
    for i in range(-9, 10):
        s.box(0.73 * i, -1, 5.56, 0.027, 10, 0.05, "53767b")
    for i, (x, y, r) in enumerate(
        [
            (-3.74, 3.55, 0.62),
            (-2.42, 3.62, 0.44),
            (-1.37, 2.82, 0.72),
            (0.46, 3.02, 1.0),
            (2.34, 3.61, 0.56),
            (3.72, 2.53, 0.72),
            (-2.85, 1.7, 0.65),
            (-0.99, 1.11, 0.48),
            (1.89, 1.68, 0.53),
            (-0.56, 4.64, 0.49),
            (1.6, 5.3, 0.6),
            (-4.56, 1.28, 0.52),
        ]
    ):
        body = ["e38463", "fcc779", "82b1a3", "dfa450"][i % 4]
        if i in (1, 3, 4, 8):
            s.box(x, y - 1.93 * r, 5.48, 1.19 * r, 1.75 * r, 0.09, lit(body, 0.76))
            s.box(x, y - 1.81 * r, 5.4, 0.83 * r, 1.36 * r, 0.04, "364855")
            mark(s, x, y - 0.65 * r, 5.35, 0.09 * r, -0.85 * r, 0.04 * r, brass)
            disk(s, x + 0.09 * r, y - 1.51 * r, 5.33, 0.20 * r, brass)
        clock(
            s,
            x,
            y,
            5.23 + s.r.uniform(-0.075, 0.075),
            r,
            body,
            ["f9edc7", "d7e6dc", "fac2a5"][i % 3],
            s.r.uniform(-pi, pi),
            s.r.uniform(-pi, pi),
        )
    return s


def moth(s, x, y, z, w, bright, spot):
    for side in (-1, 1):

        def wing(pts, c, side=side):
            s.poly(
                [(x + side * dx * w, y + dy * w, z + dz * w) for dx, dy, dz in pts], c
            )

        wing(
            [
                (0.025, 0, 0),
                (0.15, -0.41, -0.084),
                (0.40, -0.32, -0.11),
                (0.52, -0.11, -0.09),
                (0.21, 0.09, -0.03),
            ],
            lit(bright, 0.77),
        )
        wing(
            [
                (0.012, 0, 0),
                (0.41, 0.37, -0.12),
                (0.66, 0.43, -0.13),
                (0.61, 0.09, -0.13),
                (0.35, -0.12, -0.13),
            ],
            bright,
        )
        wing([(0.41, 0.36, -0.15), (0.66, 0.43, -0.15), (0.62, 0.19, -0.15)], ink)
        disk(s, x + side * 0.42 * w, y + 0.15 * w, z - 0.16 * w, 0.071 * w, spot, 10)
        disk(s, x + side * 0.29 * w, y - 0.24 * w, z - 0.16 * w, 0.064 * w, brass, 10)
        mark(s, x, y + 0.09 * w, z - 0.03, side * 0.13 * w, 0.19 * w, 0.022 * w, ink)
    s.cone(x, y - 0.23 * w, z - 0.035, 0.025 * w, 0.048 * w, 0.35 * w, ink)
    disk(s, x, y + 0.13 * w, z - 0.05, 0.066 * w, ink)


def moth_archive():
    s = Set(392)
    s.height = 2.25
    s.box(0, -1, 5.2, 15, 8, 0.10, "deaa70")
    for j in range(4):
        for i in range(6):
            x = -5.40 + i * 2.05 + 0.20 * (j % 2)
            y = -0.95 + j * 1.61
            z = 4.95 + s.r.uniform(-0.085, 0.085)
            col = ["e8794f", "5da696", "d59346", "7996bc", "ce7794"][(j * 2 + i) % 5]
            s.box(x, y, z, 1.92, 1.47, 0.17, "805548")
            s.box(x, y + 0.065, z - 0.09, 1.78, 1.33, 0.025, "fff1cf")
            moth(s, x, y + 0.82, z - 0.13, s.r.uniform(0.81, 1.12), col, "fbe4a2")
            s.box(x, y + 0.13, z - 0.12, 0.45, 0.065, 0.018, "dab575")
    return s


def vinyl(s, x, y, z, r, label):
    disk(s, x, y, z, r, "293647")
    for i, b in enumerate([0.87, 0.85, 0.71, 0.68]):
        disk(s, x, y, z - 0.002 * (i + 1), r * b, ["455463", "293647"][i % 2])
    disk(s, x, y, z - 0.011, r * 0.29, label)
    disk(s, x, y, z - 0.014, r * 0.044, "fcdfc3")


def listening_loft():
    s = Set(939)
    s.height = 1.45
    s.base("c48768", "ab7259", 0.82)
    walls(s, "d69b82", "824f4f", 6.9)
    palette = ["dfab52", "439799", "e67572", "62709e", "f4cc79"]
    for i in range(4):
        x = -2.9 + i * 1.62
        s.box(x, 1.41, 6.72, 1.36, 1.36, 0.10, palette[i])
        vinyl(s, x, 2.10, 6.61, 0.54, palette[(i + 2) % 5])
    for x in [-2, 2.1]:
        s.box(x, 0, 4.9, 0.83, 1.8, 0.7, "76513e")
        s.box(x, 0.075, 4.537, 0.71, 1.65, 0.022, "343542")
        for y, r in [(0.56, 0.26), (1.38, 0.14)]:
            disk(s, x, y, 4.51, r, "806b5b")
            disk(s, x, y, 4.50, r * 0.81, "424550")
            disk(s, x, y, 4.49, r * 0.4, "283340")
    # Record player with layered platter and hinged turquoise lid
    s.table(0.20, 5.11, 2.84, 0.91, 0.82, "b67e56")
    s.box(0.06, 0.82, 5.05, 1.12, 0.18, 0.67, "599b99")
    s.box(0.06, 1, 5.37, 1.12, 0.62, 0.05, "506a73")
    s.cone(-0.10, 1.01, 5.05, 0.3, 0.3, 0.023, "30303b", 24)
    s.cone(-0.10, 1.034, 5.05, 0.10, 0.10, 0.008, "f3b977")
    s.box(0.43, 1.04, 5.06, 0.034, 0.03, 0.42, brass)
    s.box(0.37, 1.04, 4.85, 0.15, 0.034, 0.034, brass)
    # Record sleeves in open wooden bins
    for i in range(2):
        x = -1.32 + i * 0.65
        crate(s, x, 0.0, 3.25, 0.60, 0.83, 0.51)
        for j in range(8):
            s.box(
                x,
                0.32,
                2.98 + 0.075 * j,
                0.54,
                0.5 + 0.024 * j,
                0.04,
                palette[(i + j) % 5],
            )
        disk(s, x, 0.65, 2.951, 0.11, cream)
    lamp(s, 0.95, 2.68, 4.6, "ea9956")
    s.plant(3, 0, 6.26, 1.24)
    return s


def soda_counter():
    s = Set(151)
    s.height = 1.43
    s.base("d8e3ce", "a9bdb6", 0.68)
    walls(s, "8ec8bd", "77ada5", 6.5)
    window(s, 2.28, 1.52, 6.31, 1.8, 1.52, "5d9298")
    # Retro tiled backsplash and raised medallion with a cone motif
    for i in range(-11, 12):
        s.box(i * 0.36, 1.02, 6.38, 0.18, 0.19, 0.04, cream)
    disk(s, -0.55, 2.35, 6.31, 0.8, cream)
    disk(s, -0.55, 2.35, 6.29, 0.72, "dc7174")
    s.poly([(-0.79, 2.39, 6.24), (-0.31, 2.39, 6.24), (-0.56, 1.83, 6.24)], "fac577")
    disk(s, -0.55, 2.56, 6.21, 0.27, "ffecd3")
    disk(s, -0.44, 2.78, 6.19, 0.07, "c34752")
    s.box(0, 0, 4.95, 7.8, 1.0, 0.75, "dc7774")
    for y in [0.20, 0.27, 0.85]:
        s.box(0, y, 4.55, 7.8, 0.027, 0.02, "ffceab")
    s.box(0, 1, 4.89, 7.93, 0.11, 0.89, cream)
    for x in [-2.0, -0.75, 0.5, 1.75]:
        s.cone(x, 0, 3.53, 0.24, 0.20, 0.043, "667982")
        s.cone(x, 0.043, 3.53, 0.064, 0.063, 0.59, "77989c")
        s.cone(x, 0.63, 3.53, 0.27, 0.27, 0.067, "f4c894")
        s.cone(x, 0.70, 3.53, 0.27, 0.24, 0.076, "d96463")
    for i in range(5):
        x = -2.46 + i * 0.31
        s.cone(x, 1.12, 4.93, 0.09, 0.09, 0.31, ["85a44d", "e79647", "59a1af"][i % 3])
        s.cone(x, 1.43, 4.93, 0.09, 0.031, 0.095, "8bb3a3")
        s.cone(x, 1.52, 4.93, 0.032, 0.032, 0.14, "789892")
        s.cone(x, 1.17, 4.93, 0.092, 0.092, 0.12, cream)
    for i, col in enumerate(["f09b9c", "fbd477", "b57d63"]):
        x = 0.68 + i * 0.53
        s.cone(x, 1.12, 4.81, 0.074, 0.14, 0.41, col)
        s.globe(x, 1.46, 4.81, 0.14, cream, 9, 0.65)
        s.globe(x + 0.03, 1.61, 4.81, 0.047, "dd5260")
        mark(s, x, 1.52, 4.81, 0.14, 0.33, 0.033, "b95551")
    for x in (-2.07, 1.35):
        lamp(s, x, 2.86, 5.43, "e77869")
    return s


SCENES = {
    f.__name__: f
    for f in (
        fern_house,
        citrus_arcade,
        atlas_room,
        kiln_workshop,
        tidal_quay,
        winter_post,
        clock_gallery,
        moth_archive,
        listening_loft,
        soda_counter,
    )
}
