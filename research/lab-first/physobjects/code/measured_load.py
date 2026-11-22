import io
import pickle
from pathlib import Path

import lz4.block
import numpy as np


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        known = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        }
        return known[module, name]


def read():
    data = lz4.block.decompress(Path("household.pklz").read_bytes())
    return Safe(io.BytesIO(data)).load()
