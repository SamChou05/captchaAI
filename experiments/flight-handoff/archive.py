"""Read historical CodaLab flight-search training results using only the standard library."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shlex
from urllib.request import urlopen


API = "https://worksheets.codalab.org/rest/bundles"
TASK = "flight.Alaska-auto"
FOLDER = "2017-10-16_second-turk"
METADATA = "contents/blob/data/experiments/0_unnamed/metadata.txt"

# All seven matches with readable evaluation metadata from the 48 public
# bundles named flight.Alaska-auto_pge or flight.Alaska-auto_bc_rl. Include
# failed jobs and repeated seeds. Selection uses the demo folder and cap.
BUNDLES = (
    "0x86d7dd2acacb4bfab28165b0bbb02134",
    "0xa73122c8dfc44101ad091c5d8f6b1b1c",
    "0xb9a9e17128e54ba1b042c56c75fe9c38",
    "0xced6416e48864bb291f3b05f01d8565b",
    "0x68ba319d319e42d88bedbdbd71d8691b",
    "0x9164265c62ca40d592e54a04e665d8eb",
    "0xc2a5afe71c884562be852edc00a417c4",
)


def read_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def audit(bundle_id):
    url = f"{API}/{bundle_id}"
    bundle = read_json(url)["data"]
    run = read_json(f"{url}/{METADATA}")
    attrs = bundle["attributes"]
    command = shlex.split(attrs["command"])
    config, stats = run["config"], run["stats"]
    demos = config["demonstrations"]
    if (bundle["id"] != bundle_id or config["env"]["subdomain"] != TASK
            or demos["base_dir"] != FOLDER or demos["max_to_use"] != 10):
        raise ValueError(f"Unexpected task or demonstration configuration in {url}")
    name = attrs["metadata"]["name"]
    method = {f"{TASK}_pge": "DOMNET+WGE", f"{TASK}_bc_rl": "DOMNET+BC+RL"}[name]
    selection = stats["best_avg_reward"]
    last_test = stats["test_big"]["avg_reward"]
    return {
        "bundle": bundle_id,
        "method": method,
        "training_seed": int(command[command.index("-r") + 1]),
        "source_bundle": next(d["parent_uuid"] for d in attrs["dependencies"]
                              if d["parent_name"] == "variational-rl"),
        "state": attrs["state"],
        "failure_reason": attrs["metadata"].get("failure_message"),
        "requested_demos": demos["max_to_use"],
        "reported_demos": stats["num_demonstrations"],
        "episodes_per_large_evaluation": config["log"]["episodes_to_evaluate_big"],
        "selected_step": selection["hit_time"],
        "selected_mean_test_reward": selection["value"],
        "last_evaluated_step": last_test["last_seen"],
        "last_mean_test_reward": last_test["latest"],
        "metadata_url": f"{url}/{METADATA}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(audit, BUNDLES))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Historical archive audit failed: {error}\n")
    print(json.dumps({
        "task": TASK,
        "measure": "Archived mean test reward from the original authors' jobs.",
        "checkpoint_rule": (
            "stats.best_avg_reward records the test score at the first step achieving "
            "the highest train_big score observed so far. The released implementation "
            "uses positive seeds 1..500 for train_big and negative seeds for test_big."
        ),
        "interpretation": (
            "Jobs span different code bundles and training budgets. The archive does "
            "not identify which jobs generated Figure 4. These are historical logs."
        ),
        "runs": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
