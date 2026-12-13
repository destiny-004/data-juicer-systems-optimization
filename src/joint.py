"""Calibrate queue concurrency and asymmetric FFmpeg stage threads, then test held-out clips."""

import argparse
import json
import os
import random
import shutil
import statistics
import time
from pathlib import Path

from mechanisms import ENV, namespace, trial
from checks import validate
from experiment import cpu_budget
from prepare import ROOT, build_isolated as build, write_manifest
from workload import dump

GRID = {
    "4-auto": (4, (0, 0, 0)), "8-auto": (8, (0, 0, 0)),
    "4-112": (4, (1, 1, 2)), "4-212": (4, (2, 1, 2)), "4-114": (4, (1, 1, 4)),
    "6-112": (6, (1, 1, 2)), "8-112": (8, (1, 1, 2)), "8-111": (8, (1, 1, 1)),
}


def held_out(full_path, calibration_path):
    entire = json.loads(full_path.read_text(encoding="utf-8"))
    subset = json.loads(calibration_path.read_text(encoding="utf-8"))
    rows = [row for row in entire["rows"] if row["videos"][0] not in subset["assets"]]
    assets = {row["videos"][0]: entire["assets"][row["videos"][0]] for row in rows}
    if set(assets) & set(subset["assets"]):
        raise RuntimeError("Calibration and held-out asset IDs overlap")
    if {value["sha256"] for value in assets.values()} & {value["sha256"] for value in subset["assets"].values()}:
        raise RuntimeError("Calibration and held-out media checksums overlap")
    return write_manifest("W2-held-out", assets, rows, entire["source"])


def study(config):
    os.environ.update(ENV)
    evidence = config.evidence.resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    scratch = ROOT / "runs" / f"joint-{time.time_ns()}"
    scratch.mkdir(parents=True)
    cpus = cpu_budget(config.budget)
    rng = random.Random(config.seed)
    all_items = build("W2", 6)
    calibration = build("W2-half", 6)
    test = held_out(all_items, calibration)
    for path in (calibration, test):
        shutil.copy2(path, evidence / f"input-{path.name}")
    calibration_rows = []
    selected = {name: preset for name, preset in GRID.items() if preset[0] <= len(cpus)}
    if not any(name.endswith("-auto") for name in selected):
        raise ValueError("Joint calibration needs at least four cores")
    for block in range(1, config.pilot_repeats + 1):
        for name in rng.sample(list(selected), len(selected)):
            label = f"tune-{block}-{name}"
            args = namespace(calibration, scratch / label, cpus, *selected[name], None, schedule="dynamic")
            row = trial(evidence / "pilot" / label, args, label)
            row.update(config=name, block=block)
            calibration_rows.append(row)
            shutil.rmtree(args.output)
    medians = {}
    for name in selected:
        runs = [row for row in calibration_rows if row["config"] == name]
        medians[name] = {"seconds": statistics.median(row["seconds"] for row in runs),
                         "cpu_s": statistics.median(row["cpu_s"] for row in runs)}
    default = min((name for name in medians if name.endswith("-auto")), key=lambda name: medians[name]["seconds"])
    capped = [name for name in medians if not name.endswith("-auto")]
    fastest = min(capped, key=lambda name: medians[name]["seconds"])
    limit = medians[default]["seconds"] * 1.05
    within_limit = [name for name in capped if medians[name]["seconds"] <= limit]
    mapping = {"auto": default, "capped": fastest}
    if within_limit:
        economical = min(within_limit, key=lambda name: medians[name]["cpu_s"])
        if economical != fastest:
            mapping["economical"] = economical
    dump(evidence / "tuning.json", {
        "grid": selected, "medians": medians, "selected": mapping, "latency_limit_s": limit,
        "cpu_policy": "lowest CPU time among capped settings within 105% of the fastest auto calibration",
        "calibration_rows": calibration_rows,
    })
    rows, checks = [], []
    for case, manifest in (("W2-held-out", test),):
        label = f"{case}-warmup"
        warmup = namespace(manifest, scratch / label, cpus, *selected[default], None, schedule="dynamic")
        trial(evidence / "warmup" / label, warmup, label)
        shutil.rmtree(warmup.output)
        representatives = {}
        for block in range(1, config.repeats + 1):
            for mode in rng.sample(list(mapping), len(mapping)):
                label = f"{case}-r{block:02d}-{mode}"
                args = namespace(manifest, scratch / label, cpus, *selected[mapping[mode]], None, schedule="dynamic")
                observation = trial(evidence / "raw" / label, args, label)
                observation.update(variant=mode, block=block, configuration=mapping[mode])
                rows.append(observation)
                dump(evidence / "observations.json", rows)
                if block == 1:
                    representatives[mode] = args
                else:
                    shutil.rmtree(args.output)
        reference, _ = validate(manifest, representatives["auto"].output / "output.jsonl")
        for mode, args in representatives.items():
            actual, decoded = validate(manifest, args.output / "output.jsonl")
            if actual != reference:
                raise RuntimeError(f"Decoding changed under {mode}/{case}")
            checks.append({"case": case, "variant": mode, "rows": len(actual),
                           "distinct_decoded_outputs": decoded, "passed": True, "signatures": actual})
            shutil.rmtree(args.output)
        dump(evidence / "correctness.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2712)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pilot-repeats", type=int, default=2)
    args = parser.parse_args()
    if args.budget < 4 or args.repeats < 1 or args.pilot_repeats < 1:
        parser.error("Require at least four CPUs and positive repeat counts")
    study(args)
