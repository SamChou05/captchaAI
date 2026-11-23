"""Build a self-contained buyer package from a completed, public run export."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

if __package__:
    from .media import MediaError, render_film, verified_path
else:
    from media import MediaError, render_film, verified_path


def check(condition, message):
    if not condition:
        raise MediaError(f"Cannot package this run: {message}.")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False).encode("ascii") + b"\n"


def inspect_public_fields(value):
    if isinstance(value, list):
        for item in value:
            inspect_public_fields(item)
    elif isinstance(value, dict):
        credentials = {"token", "invite", "invite_digest", "visitor_key", "participant", "admin_token",
                       "session_token", "publisher_secret", "authorization"}
        check(credentials.isdisjoint(value), "record contains private credentials or identifiers")
        for item in value.values():
            inspect_public_fields(item)


def validate_cut(clip, cut, budget):
    start, end = cut["in_ms"], cut["out_ms"]
    minimum = min(200, budget, clip["duration_ms"])
    check(type(start) is int and type(end) is int and 0 <= start < end <= clip["duration_ms"]
          and minimum <= end - start <= budget, "record contains an invalid trim")


def replay_relay(record):
    """Reconstruct immutable workspaces in creation order, following each parent's committed result."""
    manifest = record["manifest"]
    sources = {clip["id"]: clip for clip in manifest["clips"]}
    budget = manifest["max_duration_ms"]
    submitted = {}
    for attempt in record["attempts"]:
        if attempt["status"] == "submitted":
            check(attempt["task_id"] not in submitted, "multiple commits for one assignment")
            submitted[attempt["task_id"]] = attempt["result"]
    trims, comparisons, sequences, reviews = {}, {}, {}, {}
    completed, used_as_parent = set(), set()
    approved_review_id = None
    approved_timelines = []
    for task in record["tasks"]:
        task_id, kind, parents = task["id"], task["kind"], task["parents"]
        check(task_id not in completed and set(parents) <= completed and len(set(parents)) == len(parents),
              "task graph has repeated or missing dependencies")
        check(task["status"] == "done" and task_id in submitted and task["result"] == submitted[task_id],
              "task does not match its committed attempt")
        completed.add(task_id)
        used_as_parent.update(parents)
        data, result = task["input"], task["result"]
        if kind == "trim":
            source = sources[task["clip_id"]]
            check(not parents and data["clip"] == source, "trim has an unexpected source")
            validate_cut(source, result, budget)
            trims[task_id] = {**source, "in_ms": result["in_ms"], "out_ms": result["out_ms"]}
        elif kind == "compare":
            check(len(parents) == 2 and all(p in trims for p in parents), "comparison needs two trim parents")
            candidates = [{"id": p, "in_ms": trims[p]["in_ms"], "out_ms": trims[p]["out_ms"]} for p in parents]
            chosen = result["candidate_id"]
            source = sources[task["clip_id"]]
            check(data["clip"] == source and all(trims[p]["id"] == source["id"] for p in parents)
                  and candidates == data["candidates"] and chosen in parents, "comparison has inconsistent branches")
            comparisons[task_id] = trims[chosen]
        elif kind == "sequence":
            if len(parents) == 1 and parents[0] in reviews:
                previous, feedback = reviews[parents[0]]
                check(feedback["decision"] == "revise" and data["feedback"] == feedback["note"]
                      and data["previous_order"] == previous["order"], "revision does not continue its reviewed cut")
                pool = previous["pool"]
            else:
                check(len(parents) == len(sources) and all(p in comparisons for p in parents),
                      "sequence is missing an accepted comparison")
                pool = {comparisons[p]["id"]: comparisons[p] for p in parents}
                check(pool.keys() == sources.keys(), "sequence uses duplicate or missing source clips")
            check(data["clips"] == [pool[key] for key in sources], "sequence input differs from the chosen trims")
            order = result["order"]
            check(isinstance(order, list) and bool(order) and len(set(order)) == len(order)
                  and set(order) <= pool.keys(), "sequence order is inconsistent")
            selected = [pool[key] for key in order]
            check(sum(c["out_ms"] - c["in_ms"] for c in selected) <= budget, "sequence exceeds its runtime")
            sequences[task_id] = {"pool": pool, "order": order, "selected": selected}
        elif kind == "review":
            check(len(parents) == 1 and parents[0] in sequences, "review lacks its source sequence")
            sequence = sequences[parents[0]]
            check(data["timeline"] == sequence["selected"] and result["decision"] in ("approve", "revise"),
                  "review did not see the committed sequence")
            reviews[task_id] = (sequence, result)
            if result["decision"] == "approve":
                check(result == record["review"], "approval differs from the final review")
                approved_review_id = task_id
                approved_timelines.append([{"clip_id": c["id"], "in_ms": c["in_ms"], "out_ms": c["out_ms"]}
                                          for c in sequence["selected"]])
        else:
            raise MediaError("Cannot package an unknown task type.")
    check(completed == submitted.keys() and len(approved_timelines) == 1, "expected exactly one approved timeline")
    check(completed - used_as_parent == {approved_review_id}, "approval has disconnected workspaces")
    return approved_timelines[0]


def replay_solo(record):
    manifest = record["manifest"]
    sources = {c["id"]: c for c in manifest["clips"]}
    budget = manifest["max_duration_ms"]
    cuts = record["timeline"]
    check(isinstance(cuts, list) and cuts and record["approval_source"] == "editor_submit",
          "solo editor has no committed timeline")
    seen = set()
    for cut in cuts:
        clip_id = cut["clip_id"]
        check(clip_id in sources and clip_id not in seen, "unknown or repeated clip in solo timeline")
        validate_cut(sources[clip_id], cut, budget)
        seen.add(clip_id)
    check(sum(c["out_ms"] - c["in_ms"] for c in cuts) <= budget, "solo timeline exceeds its duration")
    return cuts


def readme(schema, manifest):
    shared = (
        "CAPTCHA AI / RUN DELIVERY\n\n"
        "film.mp4 is the final silent H.264 visual rough cut. edit.json lists source-relative "
        "in and out offsets in milliseconds, in playback order. Rendering uses 24 frames per second. "
        "manifest.json identifies the brief, source archive revision, excerpt offsets and SHA-256 digests. "
        "The media/ folder contains every local source proxy and poster used by the task.\n\n"
        "trace.json is the operator's public export. Editor events record observed interactions with this "
        "editor. at_ms is a client-reported offset from the start of the recorded edit, in milliseconds. "
        "A recorded overflow counts additional omitted actions. The final edit is the committed work "
        "product. The event stream records observed editing behavior, including playback, drag endpoints "
        "and submitted choices.\n\n"
    )
    if schema == "showreel-relay/1":
        shared += ("Relay task inputs preserve the workspace each person received. Parent IDs connect staged "
                   "workspaces. Each comparison names the selected trim by candidate ID. The other trim remains "
                   "an alternative. One-tap attempts have presentation=gate. Their gate.options lists the "
                   "offered source intervals and frame offsets. selected_option_id identifies the visitor's "
                   "choice, and choose.at_ms measures time from the options becoming available. "
                   "A revision preserves the earlier timeline and feedback. Only the approved "
                   "timeline appears in the film. Visitor aliases are run-scoped pseudonyms. Publisher IDs "
                   "name the source of an attempted assignment. Aliases do not verify individual identities.\n\n")
    else:
        shared += ("Solo mode gives one private invitation access to the complete editing task. The editor "
                   "submitted the timeline directly. approval_source identifies the editor as the source "
                   "of final approval.\n\n")
    scope = (manifest.get("source") or {}).get("scope", "")
    return (shared + str(manifest["title"]) + "\n" + manifest["brief"] + "\n" + scope + "\n"
            "Browser submissions alone do not establish that a human edited the film. "
            "The reviewer decision records completion under this project's brief. Human-equivalent quality, "
            "training value and any external benchmark score require separate evaluation.\n")


def bundle(record, media_dir, output_dir):
    """Verify a public export's dependencies and produce one atomic, content-keyed buyer ZIP."""
    try:
        schema, run = record["schema"], record["run"]
        check(schema in ("showreel-relay/1", "showreel-solo/1"), "unknown record schema")
        check(run["status"] == "complete" and (record["review"] or {}).get("decision") == "approve",
              "run has not finished")
        inspect_public_fields(record)
        timeline = replay_relay(record) if schema == "showreel-relay/1" else replay_solo(record)
        check(timeline == record["timeline"], "exported timeline differs from committed decisions")
        manifest = record["manifest"]
        edit = {"schema":"cutroom-edit/1", "run":run["id"], "manifest":manifest, "timeline":timeline,
                "review":record["review"]}
        sources = set()
        for clip in manifest["clips"]:
            sources.add(verified_path(clip["src"], clip["sha256"], media_dir, ".mp4"))
            sources.add(verified_path(clip["poster"], clip["poster_sha256"], media_dir, ".jpg"))
        trace = json_bytes(record)
    except (KeyError, TypeError, IndexError) as exc:
        raise MediaError("Cannot package an incomplete or malformed run record.") from exc
    directory = Path(output_dir)
    film = render_film(record, media_dir, directory)
    # Include the actual rendered bytes in the delivery identity across encoder upgrades.
    guide = readme(schema, manifest)
    with film.open("rb") as video:
        digest = hashlib.sha256(b"cutroom-package-v1\0" + trace)
        digest.update(guide.encode())
        for block in iter(lambda: video.read(1024 * 1024), b""):
            digest.update(block)
    destination = directory / f"{run['id']}-{digest.hexdigest()[:20]}.zip"
    with (directory / f"{run['id']}-delivery.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if destination.is_file() and destination.stat().st_size:
            return destination
        with tempfile.NamedTemporaryFile(suffix=".zip", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
                archive.writestr("README.txt", guide)
                archive.writestr("trace.json", trace)
                archive.writestr("edit.json", json_bytes(edit))
                archive.writestr("manifest.json", json_bytes(manifest))
                archive.write(film, "film.mp4", compress_type=ZIP_STORED)
                for source in sorted(sources):
                    archive.write(source, "media/" + source.name, compress_type=ZIP_STORED)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination
