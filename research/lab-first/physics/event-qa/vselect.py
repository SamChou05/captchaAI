import ast
import csv
import re
from collections import defaultdict

BASE = "https://huggingface.co/datasets/videophysics/videophy2_test/resolve/90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b/videophy2_test.csv"
PRED = "https://huggingface.co/datasets/videophysics/videophy2_autoeval_scores/resolve/5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c/videophy2_autoeval_scores.csv"


def allrows():
    found = defaultdict(list)
    with open("v2.csv") as f:
        rows = list(csv.DictReader(f))
    for v in rows:
        if re.search(
            "gun|arrow|sword|hammer|fenc|knife|bullet|shoot|fire|blade|harm|smash|burn|torch|slice|cutting|punch|fight|injur|explod|bomb|car |weapon|kick|throw|explosion|axe|knock|weapon|cut|rocket",
            v["caption"],
            re.IGNORECASE,
        ):
            continue
        for field, label in [
            ("physics_rules_followed", 1),
            ("physics_rules_unfollowed", 0),
            ("physics_rules_cannot_be_determined", 2),
        ]:
            try:
                questions = ast.literal_eval(v[field])
            except (ValueError, SyntaxError):
                continue
            for q in questions:
                if re.search(
                    r"\b(fall|falls|bounce|bounces|move|moves|flow|flows|roll|rolls|sinks?|rise|rises|splash|slide|slides|drop|drops|scatter|burst|bursts|tumbles?|stretch|bend|return|returns|open|close|transfer|spin|spins|rotates?|pour|lands?|rebound)\b",
                    q,
                    re.IGNORECASE,
                ):
                    found[v["caption"], q].append({**v, "answer": label})
    return [
        entry
        for entry in sorted(found.items())
        if len({v["model_name"] for v in entry[1]}) > 1
    ]


if __name__ == "__main__":
    for i, ((caption, query), items) in enumerate(allrows()):
        print(i, query)
