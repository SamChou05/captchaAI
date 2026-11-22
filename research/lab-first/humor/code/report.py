"""Regenerate all reported metrics using compact numeric evidence."""

import json

import analyze
import audience
import disagree
import plos
import semeval
import transfer


def report():
    with open("sem_data.json") as f:
        inputs = json.load(f)
    with open("ratings.json") as f:
        main = json.load(f)
    with open("cold_ratings.json") as f:
        cold = json.load(f)
    return {
        "cartoon": analyze.summarize(main),
        "popular": analyze.summarize(cold),
        "cohorts": audience.run(),
        "disagreement": disagree.run(),
        "transfer": transfer.summarize(),
        "semeval": {
            k: {"audit": v["audit"], "results": semeval.estimates(v["items"])}
            for k, v in inputs.items()
        },
        "headlines": plos.run(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
