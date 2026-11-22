"""Load published per-person ratings; factor grids are explicit source data."""

import numpy as np

from people import ROOT

C = ROOT / "cache/ntt"
NEW = "rsos251351_si_003.xlsx"
OLD = "rspb20241490_si_002.xlsx"
MOVIE = "rsos251351_si_002.mp4"


def table(file, sheet):
    import openpyxl

    rows = list(openpyxl.load_workbook(C / file, data_only=True)[sheet].values)
    v = np.array(rows[1:], float)
    assert np.isfinite(v).all() and np.all((v[:, 2:] >= 0) & (v[:, 2:] <= 1))
    grid = np.unique(np.round(v[:, :2], 2))
    assert len(grid) == 9 and len(v) == 81
    z = np.empty((v.shape[1] - 2, 9, 9))
    for row in v:
        i, j = np.searchsorted(grid, np.round(row[:2], 2))
        z[:, i, j] = row[2:]
    return grid, z


def main():
    a, x = table(NEW, "Original motion")
    b, y = table(NEW, "Scrambled motion")
    c, z = table(OLD, "Individual")
    assert np.array_equal(a, b) and np.array_equal(b, c)
    np.savez_compressed(
        ROOT / "jump_ratings.npz",
        grid=a,
        intact=x,
        scrambled=y,
        height=z.transpose(0, 2, 1),
    )


if __name__ == "__main__":
    main()
