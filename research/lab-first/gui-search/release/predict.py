"""Pairwise choice between public designs using only the task and images."""

import itertools
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, generate, load, stream_generate

TASKS = {
    "ca": (
        Path("scenario.txt").read_text(),
        "A successful first click changes the search scope to reach results outside the preselected context. Examples include choosing a relevant department or topic, clearing the filter or searching all government websites.",
    ),
    "design": (
        "Where would you click to find chicken?",
        "A successful first click lands on the correct category row of the grocery navigation menu, including its icon if present.",
    ),
}

TASKS["wr"] = (
    "Where would you click to perform a keyword search of the site?",
    "A successful click lands on the search control. The images show the homepage headers.",
)


def judge(model, processor, task, criterion, metric, images):
    question = (
        "We are choosing a design to release. Independent visitors each see one version and "
        'receive a single first-click task. The user instruction is: "'
        + task
        + '" '
        + criterion
        + " "
        "Which design will produce " + metric + " among human visitors? "
        "Answer A for the first image or B for the second image. Give only the letter."
    )
    prompt = apply_chat_template(
        processor, model.config, question, num_images=2, enable_thinking=False
    )
    ids = mx.array(
        [processor.tokenizer.encode(s, add_special_tokens=False)[0] for s in ["A", "B"]]
    )
    for response in stream_generate(
        model, processor, prompt, image=images, max_tokens=1, enable_thinking=False
    ):
        if response.logprobs is not None:
            values = response.logprobs.reshape(-1)[ids].astype(mx.float32).tolist()
            return {
                "logp": values,
                "token": int(response.token),
                "n_tokens": response.prompt_tokens,
            }
    raise ValueError("no model output")


def pairs(model, processor):
    rate = "a higher proportion of correct first clicks"
    speed = "a shorter typical time to the first correct click"
    with open("q9_pairs.jsonl", "w") as output:
        for name, indices, metric in [
            ("wr", range(1, 5), rate),
            ("ca", range(1, 8), rate),
            ("design", range(7), speed),
            ("wr", range(1, 5), speed),
        ]:
            for a, b in itertools.combinations(indices, 2):
                images = [f"{name}{i}.png" for i in [a, b]]
                f = judge(model, processor, *TASKS[name], metric, images)
                r = judge(model, processor, *TASKS[name], metric, images[::-1])
                margin = (f["logp"][0] - f["logp"][1] - r["logp"][0] + r["logp"][1]) / 2
                print(
                    json.dumps(
                        {
                            "study": name,
                            "metric": "accuracy" if metric == rate else "time",
                            "a": a,
                            "b": b,
                            "forward": f,
                            "reverse": r,
                            "margin_preferring_a": margin,
                        }
                    ),
                    file=output,
                    flush=True,
                )


def predict(model, processor, study, order, goal):
    task, criterion = TASKS[study]
    images = [f"{study}{i}.png" for i in order]
    prompt = (
        f"The {len(images)} images show alternative interface designs numbered 1 to {len(images)} "
        "in the order shown. We must choose a design before conducting a user study. Each visitor "
        "will see exactly one design and perform exactly one task. The prompt to the visitor is: "
        f'"{task}" {criterion} Which design should we release to {goal}? '
        "Describe the most promising design and why in two sentences, then end with "
        "CHOICE followed by its number in this sequence."
    )
    text = apply_chat_template(
        processor, model.config, prompt, num_images=len(images), enable_thinking=False
    )
    return generate(
        model,
        processor,
        text,
        image=images,
        temperature=0,
        max_tokens=180,
        enable_thinking=False,
        verbose=False,
    ).text


def recommendations(model, processor):
    with open("recommendations.jsonl", "w") as out:
        for name, keys in [
            ("wr", [2, 4]),
            ("wr", [1, 2, 3, 4]),
            ("ca", [1, 2, 3, 4, 5, 6, 7]),
            ("design", [0, 1, 2, 3, 4, 5, 6]),
        ]:
            goal = (
                "minimize the typical time to click the correct row"
                if name == "design"
                else "maximize the proportion of visitors making a correct first click"
            )
            for order in (keys, keys[::-1]):
                response = predict(model, processor, name, order, goal)
                print(
                    json.dumps({"study": name, "order": order, "response": response}),
                    file=out,
                    flush=True,
                )


def single(model, processor):
    with open("single.jsonl", "w") as out:
        for name, keys in [
            ("wr", range(1, 5)),
            ("ca", range(1, 8)),
            ("design", range(7)),
        ]:
            task, criterion = TASKS[name]
            question = (
                f'Visitors each see this design once and get this prompt: "{task}" {criterion} '
                "Briefly identify the target and the main cause of error or delay. Then predict the "
                "percentage of people whose first click succeeds and the typical time to click in seconds. "
                "End with ESTIMATE [percentage, seconds], with two numbers. Use at most 50 words."
            )
            text = apply_chat_template(
                processor, model.config, question, num_images=1, enable_thinking=False
            )
            for key in keys:
                response = generate(
                    model,
                    processor,
                    text,
                    image=[f"{name}{key}.png"],
                    temperature=0,
                    max_tokens=120,
                    enable_thinking=False,
                    verbose=False,
                )
                print(
                    json.dumps(
                        {"study": name, "design": key, "response": response.text}
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    model, processor = load(sys.argv[1])
    if len(sys.argv) == 2:
        pairs(model, processor)
        recommendations(model, processor)
    single(model, processor)
