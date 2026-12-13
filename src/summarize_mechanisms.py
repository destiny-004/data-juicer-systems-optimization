"""Derive publication tables, paired intervals and figures from raw evidence."""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from analyze import paired_interval
import matplotlib.pyplot as plt

from profile_stacks import collapsed, draw, sample_stacks
from verify import read_jsonl
from workload import dump

COLORS = ("#205f83", "#3b8375", "#bc7544", "#765b99")
TITLES = {
    "auto-threads": "Auto FFmpeg", "base": "Tuned static", "lpt": "Static LPT", "fifo": "Queue FIFO",
    "dynamic": "Queue LPT", "adaptive": "Shape threads", "lease": "Core leases", "dynamic-lease": "Queue + lease",
    "filter-after": "Filter late", "filter-before": "Filter early", "filter-plus-queue": "Early + queue",
    "cli-area": "FFmpeg area", "libav-area": "libav area", "avx2-area": "AVX2 area", "reuse": "Media reuse",
}
COUNTERS = (
    "seconds", "cpu_s", "jobs", "samples_in", "samples_out", "avg_cpu_fraction", "longest_worker_s",
    "drain_tail_s", "lease_wait_s", "bytes_written", "voluntarily_switched", "involuntarily_switched",
    "cli_calls", "workers", "child_wall_s",
)


def table(path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def central(rows):
    value = {key: statistics.median(run[key] for run in rows) for key in COUNTERS}
    for stage in rows[0]["phases"]:
        value[f"phase_{stage}_s"] = statistics.median(run["phases"][stage] for run in rows)
    video_stages = {name for row in rows for name in row["video_stages_s"]}
    for part in sorted(video_stages):
        value[f"video_{part}_s"] = statistics.median(row["video_stages_s"].get(part, 0) for row in rows)
    value["samples_per_s"] = value["samples_out"] / value["seconds"]
    value["sd_seconds"] = statistics.stdev(row["seconds"] for row in rows) if len(rows) > 1 else 0
    return value


def compare(groups, case, reference, mode):
    base = {r["block"]: r["seconds"] for r in groups[case, reference]}
    alternative = {r["block"]: r["seconds"] for r in groups[case, mode]}
    lo, hi = paired_interval(base, alternative)
    return statistics.median(base.values()) / statistics.median(alternative.values()), lo, hi


def inspect_profile(root):
    diagnosis = root / "diagnosis"
    if not diagnosis.is_dir():
        return {}
    stages = json.loads((diagnosis / "serial-stages.json").read_text(encoding="utf-8"))
    totals = Counter()
    for clip in stages:
        totals.update(clip["stages"])
    samples = diagnosis / "thread-samples.json"
    active = [event for event in json.loads(samples.read_text()) if event["processes"] > 5] if samples.exists() else []
    stacks = diagnosis / "perf-stacks.txt.gz"
    freq = Counter(command for command, _ in sample_stacks(stacks)) if stacks.is_file() else Counter()
    output = {
        "serial_clips": len(stages), "serial_stage_total_s": totals, "sampled_thread_names": freq,
        "perf_cpu_clock_samples": sum(freq.values()),
        "observed_runnable_peak": max((event["running_or_runnable"] for event in active), default=0),
        "observed_live_threads_peak": max((sum(event["thread_states"].values()) for event in active), default=0),
    }
    if (diagnosis / "observation.json").exists():
        output["baseline"] = json.loads((diagnosis / "observation.json").read_text())
    return output


def barplot(rows, path, axis, order, label=None):
    present = [row for key in order for row in rows if row["variant"] == key]
    if not present:
        return
    fig, ax = plt.subplots(figsize=(9, 3.1), layout="constrained")
    y = [row[axis] for row in present]
    widths = ax.bar(range(len(present)), y, color=[COLORS[0] if row["variant"] == "base" else COLORS[1]
                                                 for row in present], width=0.67)
    ax.bar_label(widths, fmt="%.2f", padding=3)
    ax.set_xticks(range(len(present)), [TITLES[row["variant"]] for row in present],
                  rotation=21 if len(present) > 5 else 0, ha="right" if len(present) > 5 else "center")
    ax.set_ylim(0, max(y)*1.2)
    ax.set_ylabel(label or "End-to-end time (s)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def figures(root, aggregates, diagnosis):
    folder = root / "results"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for case, order, name in (
        ("W2", ["auto-threads", "base", "lpt", "fifo", "dynamic", "adaptive", "lease", "dynamic-lease"], "w2.png"),
        ("W5", ["base", "dynamic", "lease", "filter-after", "filter-before", "filter-plus-queue"], "w5.png"),
    ):
        barplot([r for r in aggregates if r["case"] == case], folder / name, "seconds", order)
    if diagnosis.get("perf_cpu_clock_samples"):
        stacks, _ = collapsed(root / "diagnosis" / "perf-stacks.txt.gz")
        fig, ax = plt.subplots(figsize=(9, 2.35), layout="constrained")
        draw(ax, stacks, "W2 baseline · sampled user-space stacks")
        fig.savefig(folder / "cpu-flame.png", dpi=190, facecolor="white")
        plt.close(fig)
    phases = diagnosis.get("serial_stage_total_s")
    if phases:
        order = ("setup", "demux", "decode", "filter", "encode", "mux", "finalize")
        labels = ["Setup", "Demux", "Decode", "Scale + pad", "Encode", "Mux", "Close"]
        vals = [phases.get(x, 0) for x in order]
        fig, ax = plt.subplots(figsize=(8.8, 2.65), layout="constrained")
        rect = ax.bar(range(len(vals)), vals, color=COLORS[0], width=0.66)
        ax.bar_label(rect, fmt="%.3f", padding=3)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("Summed serial API time (s)")
        ax.set_ylim(0, max(vals)*1.25)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(folder / "stages.png", dpi=190, facecolor="white")
        plt.close(fig)
    tuning_path = root / "tuning.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        sorted_times = sorted(tuning["seconds"].items(), key=lambda item: item[1], reverse=True)
        ys = [key for key, _ in sorted_times]
        xs = [value for _, value in sorted_times]
        fig, ax = plt.subplots(figsize=(8.6, 3.15), layout="constrained")
        bars = ax.barh(ys, xs, color=[COLORS[1] if name == tuning["tuned"] else COLORS[0] for name in ys],
                       height=0.7)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xlim(0, max(xs) * 1.17)
        ax.set_xlabel("W2-half median time (s)")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        fig.savefig(folder / "tuning.png", dpi=190, facecolor="white")
        plt.close(fig)


def analyze(root):
    folder = root / "results"
    folder.mkdir(exist_ok=True)
    runs = json.loads((root / "observations.json").read_text())
    groups = defaultdict(list)
    for run in runs:
        entries = read_jsonl(root / "raw" / run["label"] / "jobs.jsonl")
        if entries:
            first = min(event["start"] for event in entries)
            last = max(event["end"] for event in entries)
            run["phases"].update(map_startup=first - run["mapping_start"],
                                 media_span=last - first, map_finish=run["mapping_end"] - last)
        groups[run["case"], run["variant"]].append(run)
    aggregates = []
    for (case, variant), rows in sorted(groups.items()):
        reference = "filter-after" if variant.startswith("filter-") else (
            "libav-area" if variant.endswith("-area") else "base"
        )
        if (case, reference) not in groups or len(groups[case, reference]) != len(rows):
            continue
        speed, lo, hi = compare(groups, case, reference, variant)
        aggregates.append(dict(case=case, variant=variant, reference=reference, n=len(rows),
                               speedup=speed, ci95_lo=lo, ci95_hi=hi, **central(rows)))
    contrasts = []
    for case, a, b in (
        ("W2", "auto-threads", "base"), ("W2", "lpt", "dynamic"), ("W2", "fifo", "dynamic"),
        ("W2", "dynamic", "dynamic-lease"), ("W4", "auto-threads", "base"), ("W5", "filter-before", "filter-plus-queue"),
        ("W1", "cli-area", "avx2-area"), ("W1", "libav-area", "avx2-area"),
    ):
        if (case, a) in groups and (case, b) in groups and len(groups[case, a]) == len(groups[case, b]):
            speed, lo, hi = compare(groups, case, a, b)
            contrasts.append({"case": case, "reference": a, "variant": b, "speedup": speed,
                              "ci95_lo": lo, "ci95_hi": hi})
    diagnosis = inspect_profile(root)
    joint_path = root / "joint" / "observations.json"
    joint = []
    if joint_path.is_file():
        joint_groups = defaultdict(list)
        for row in json.loads(joint_path.read_text(encoding="utf-8")):
            joint_groups[row["case"], row["variant"]].append(row)
        for (case, mode), rows in sorted(joint_groups.items()):
            if (case, "auto") not in joint_groups or len(rows) != len(joint_groups[case, "auto"]):
                continue
            speed, lo, hi = compare(joint_groups, case, "auto", mode)
            joint.append(dict(case=case, variant=mode, n=len(rows), speedup=speed, ci95_lo=lo,
                              ci95_hi=hi, configuration=rows[0]["configuration"], **central(rows)))
    kernel_path = root / "kernel" / "kernel.json"
    kernel = json.loads(kernel_path.read_text()) if kernel_path.is_file() else {}
    table(folder / "summary.csv", aggregates)
    table(folder / "contrasts.csv", contrasts)
    table(folder / "joint.csv", joint)
    table(folder / "trials.csv", [{k: v for k, v in row.items() if isinstance(v, (int, float, str))}
                                  for row in runs])
    dump(folder / "summary.json", {"aggregates": aggregates, "contrasts": contrasts,
                                   "diagnosis": diagnosis, "joint": joint, "kernel": kernel})
    figures(root, aggregates, diagnosis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    analyze(parser.parse_args().evidence)
