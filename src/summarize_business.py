"""Compute delivery metrics from the timed runs and their output manifests."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
FRAME_RATE = 24


@dataclass(frozen=True)
class Delivery:
    blocks: frozenset
    inputs: int
    transcodes: int
    outputs: tuple
    median_seconds: float


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_deliveries(directory, case, modes, time_key):
    observations = read_json(directory / "observations.json")
    deliveries = {}
    for mode in modes:
        runs = [
            row
            for row in observations
            if row["case"] == case and row["variant"] == mode
        ]
        blocks = frozenset(row["block"] for row in runs)
        if not runs or len(blocks) != len(runs):
            raise ValueError(f"Missing or duplicate trial blocks for {case}/{mode}")
        output_sets, counts, elapsed = set(), set(), []
        for observation in runs:
            trial = directory / "raw" / observation["label"]
            run = read_json(trial / "run.json")
            with (trial / "output.jsonl").open(encoding="utf-8") as manifest:
                rows = [json.loads(line) for line in manifest]
            outputs = tuple((row["id"], row["source_frames"]) for row in rows)
            if (
                not outputs
                or len(outputs) != run["samples_out"]
                or len({key for key, _ in outputs}) != len(outputs)
                or any(len(row["videos"]) != 1 for row in rows)
            ):
                raise ValueError(
                    f"Invalid output count or sample-to-video mapping in {trial}"
                )
            output_sets.add(outputs)
            counts.add((run["samples_in"], run["jobs"]))
            seconds = (
                read_json(trial / "clock.json")["process_s"]
                if time_key == "process_s"
                else run["seconds"]
            )
            if seconds <= 0 or seconds != observation[time_key]:
                raise ValueError(f"Inconsistent elapsed time in {trial}")
            elapsed.append(seconds)
        if len(output_sets) != 1 or len(counts) != 1:
            raise ValueError(
                f"Delivery or transcode count changed between trials for {case}/{mode}"
            )
        inputs, transcodes = counts.pop()
        deliveries[mode] = Delivery(
            blocks, inputs, transcodes, output_sets.pop(), median(elapsed)
        )
    return deliveries


def comparison(study, case, time_basis, reference, optimized, delivery):
    base, tune = delivery[reference], delivery[optimized]
    if (base.blocks, base.inputs, base.outputs) != (
        tune.blocks,
        tune.inputs,
        tune.outputs,
    ):
        raise ValueError(
            f"Unmatched inputs, blocks or delivered rows for {study}/{case}: {reference}/{optimized}"
        )
    count = len(base.outputs)
    frames = sum(frames for _, frames in base.outputs)
    video_seconds = frames / FRAME_RATE
    return {
        "study": study,
        "workload": case,
        "timer": time_basis,
        "blocks": len(base.blocks),
        "reference": reference,
        "optimized": optimized,
        "inputs": base.inputs,
        "delivered": count,
        "retained_fraction": count / base.inputs,
        "delivered_frames": frames,
        "delivered_video_s": video_seconds,
        "reference_transcodes": base.transcodes,
        "optimized_transcodes": tune.transcodes,
        "reference_median_s": base.median_seconds,
        "optimized_median_s": tune.median_seconds,
        "reference_samples_per_s": count / base.median_seconds,
        "optimized_samples_per_s": count / tune.median_seconds,
        "reference_video_s_per_wall_s": video_seconds / base.median_seconds,
        "optimized_video_s_per_wall_s": video_seconds / tune.median_seconds,
    }


def summarize(primary, large, strongest):
    records = []
    for case in ("W2", "W5"):
        delivery = read_deliveries(primary / case, case, ("base", "FTQ"), "seconds")
        records.append(
            comparison(
                "main_ablation", case, "manifest_to_export", "base", "FTQ", delivery
            )
        )
    delivery = read_deliveries(large, "W6", ("base", "TQ", "FTQ"), "seconds")
    for mode in ("TQ", "FTQ"):
        records.append(
            comparison(
                "large_batch", "W6", "manifest_to_export", "base", mode, delivery
            )
        )
    baselines = ("manual-native-lpt", "manual-pipe-lpt")
    for case in ("W2", "W5"):
        delivery = read_deliveries(
            strongest / "strongest", case, (*baselines, "FTQ"), "process_s"
        )
        for name in baselines:
            records.append(
                comparison(
                    "manual_lpt", case, "process_start_to_exit", name, "FTQ", delivery
                )
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=EVIDENCE / "main")
    parser.add_argument("--large", type=Path, default=EVIDENCE / "scaling" / "large")
    parser.add_argument("--strongest", type=Path, default=EVIDENCE / "manual-lpt")
    parser.add_argument(
        "--output", type=Path, default=EVIDENCE / "business-metrics.csv"
    )
    args = parser.parse_args()
    records = summarize(args.primary, args.large, args.strongest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(args.output)
