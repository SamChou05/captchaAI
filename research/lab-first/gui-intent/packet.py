"""Print only abbreviated pre-study privacy profiles for the Codex seed reader."""

from prepare import CACHE, RATINGS, read

for p in read(CACHE / "packet.jsonl"):
    d = p["profile"]
    domain = int(p["seed"]["domain"] in d["concern_domain"])
    txt = " ".join((d["privacyDetails"] or "").split())[:140]
    print(
        f"{p['uid']} {p['seed']['id']} {''.join(str(d[k]) for k in RATINGS)} {domain} {txt}"
    )
