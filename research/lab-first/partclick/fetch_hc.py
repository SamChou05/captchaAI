import pickle
from pathlib import Path

import pyarrow.parquet as pq
import requests

from rangeio import Remote

repo = "GenIntelLab/HouseCorr3D"
revision = "28ee7fb3bbfcb989d56a8b59a9bbc01b83cd5185"
root = "https://huggingface.co/datasets/" + repo
api = "https://huggingface.co/api/datasets/" + repo


def retrieve(category):
    variant = "hc3d_frame_object_test_n1000_b100_r512_mmc16_c" + category
    tree = requests.get(api + "/tree/" + revision + "/" + variant, timeout=30).json()
    row = tree[0]
    r = Remote(root + "/resolve/" + revision + "/" + row["path"], row["size"])
    p = pq.ParquetFile(r, pre_buffer=True)
    print(
        "group sizes",
        [p.metadata.row_group(k).num_rows for k in range(p.num_row_groups)],
        flush=True,
    )
    prefix = "src_object.fields."
    columns = [
        prefix + name for name in ["object_id", "mesh", "obj_kpts3d", "obj_kpts3d_mask"]
    ]
    entries = p.read_row_group(0, columns).to_pylist()
    objects = {
        obj["object_id"]: obj for q in entries for obj in [q["src_object"]["fields"]]
    }
    assert len(objects) == 5
    print(category, len(objects), r.transferred, flush=True)
    Path("house").mkdir(exist_ok=True)
    Path(f"house/{category}.pkl").write_bytes(pickle.dumps(objects))


if __name__ == "__main__":
    retrieve("teapot")
