"""Score paired zero/one/two missing targets drawn with synthetic overlay dots."""

import json
from collections import defaultdict

from localization import correct, load, read
from replay import layout, residual


def main():
    from_model = read("molmo_marked")
    counts = defaultdict(int)
    results = {}
    used = set()
    for row in load():
        uid = row["id"]
        if len(row["ref"]) < 2:
            continue
        if row["task"] == "penguin":
            counts[row["site"]] += 1
            if counts[row["site"]] > 2:
                continue
        for m in (0, 1, 2):
            hidden, shown = layout(row, m)
            key = uid + "_" + str(m)
            output = from_model[key]
            used.add(key)
            explicit = output["text"].strip().lower().rstrip(".") in (
                "there are none",
                "none",
                "there is none",
            )
            raw = residual(row["molmo"], row["ref"][shown], row["rad"])
            for method, xy in [("direct", output["xy"]), ("subtraction", raw)]:
                stats = results.setdefault(
                    f"{row['task']}_{method}_{m}", dict(trials=0, count_pass=0, exact=0)
                )
                stats["trials"] += 1
                if len(xy) != m or (m == 0 and method == "direct" and not explicit):
                    continue
                stats["count_pass"] += 1
                stats["exact"] += int(correct(row, xy, hidden) == m)
    assert set(from_model) == used
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
