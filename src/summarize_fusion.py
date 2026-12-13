"""Summarize paired experiment blocks and generate report figures."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from analyze import paired_interval
import matplotlib.pyplot as plt


COLORS = ("#196083", "#54917e", "#b66c49", "#7466a2")
SHARED = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
METRICS = ("end_to_end_s", "plan_s", "media_jobs", "ffmpeg_calls", "backend_calls", "media_cpu_s",
           "written_bytes", "longest_worker_s", "voluntary_switches", "involuntary_switches")


def csv_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def figures(results, rows):
    valid = {(r["scenario"], r["variant"]): r for r in rows if r["verified"] and "speedup" in r}
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#22394c", "xtick.color": "#22394c", "ytick.color": "#22394c",
    })
    for scenario, order, filename in (
        ("shared", SHARED, "shared.png"),
        ("main", ("separate", "auto", "general", "default", "base"), "controls.png"),
    ):
        subset = [valid[scenario, variant] for variant in order if (scenario, variant) in valid]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(8.3, 2.8), layout="constrained")
        metric = "speedup" if scenario == "shared" else "end_to_end_s"
        labels = {"base": "Tuned CLI", "separate": "Unfused", "auto": "Auto fusion",
                  "general": "General fusion", "default": "One pass"}
        heights = [r[metric] for r in subset]
        x = list(range(len(subset)))
        bars = ax.bar(x, heights, width=0.65, color=[COLORS[int(r["variant"] != "base")] for r in subset])
        if scenario == "shared":
            ax.errorbar(x, heights, yerr=[
                [max(0, r["speedup"] - r["ci95_low"]) for r in subset],
                [max(0, r["ci95_high"] - r["speedup"]) for r in subset],
            ], fmt="none", ecolor="#293d48", capsize=3, linewidth=0.8)
            ax.axhline(1, linestyle="--", linewidth=0.8, color="#637f8f")
            ax.set_ylabel("Speedup vs tuned one-pass FFmpeg")
        else:
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
            ax.set_ylabel("Median end-to-end time (s)")
        ax.set_xticks(x, [labels.get(r["variant"], r["variant"]) for r in subset])
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        fig.savefig(results / filename, dpi=190, facecolor="white")
        plt.close(fig)
    modes = [name for name in ("mixed", "shuffled") if (name, "C") in valid]
    if modes:
        fig, axes = plt.subplots(1, len(modes), figsize=(8.3, 2.7), squeeze=False, layout="constrained")
        limit = 1.23 * max(valid[mode, variant]["end_to_end_s"]
                           for mode in modes for variant in ("base", "C"))
        for ax, scenario in zip(axes[0], modes):
            costs = [valid[scenario, v]["longest_worker_s"] for v in ("base", "C")]
            times = [valid[scenario, v]["end_to_end_s"] for v in ("base", "C")]
            ax.bar([-0.19, 0.81], costs, width=0.34, label="Busiest worker", color=COLORS[0])
            ax.bar([0.19, 1.19], times, width=0.34, label="End-to-end", color=COLORS[1])
            ax.set_xticks([0, 1], ["Tuned CLI", "C"])
            ax.set_title("Grouped by format" if scenario == "mixed" else "Shuffled input")
            ax.set_ylabel("Median seconds")
            ax.set_ylim(0, limit)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.18)
        axes[0][0].legend(frameon=False, loc="upper right", fontsize=8)
        fig.savefig(results / "sharding.png", dpi=190, facecolor="white")
        plt.close(fig)


def summarize(root):
    records = json.loads((root / "observations.json").read_text(encoding="utf-8"))
    checked = json.loads((root / "correctness.json").read_text(encoding="utf-8"))
    verdict = {(r["scenario"], r["variant"]): r["passed"] for r in checked}
    groups = defaultdict(list)
    raw_rows = []
    for run in records:
        scenario, variant = run["scenario"], run["variant"]
        groups[scenario, variant].append(run)
        raw_rows.append({key: value for key, value in run.items() if isinstance(value, (int, float, str))})
    output = root / "results"
    output.mkdir(exist_ok=True)
    rows = []
    for (scenario, variant), block in sorted(groups.items()):
        eligible = [r for r in block if not r["exit_code"]]
        record = {"scenario": scenario, "variant": variant, "n": len(block), "completed": len(eligible),
                  "verified": verdict[scenario, variant]}
        if eligible:
            for metric in METRICS:
                record[metric] = statistics.median(r[metric] for r in eligible)
            record["samples"] = eligible[0]["samples"]
            record["samples_per_s"] = record["samples"] / record["end_to_end_s"]
        if record["verified"]:
            base = {r["block"]: r["end_to_end_s"] for r in groups[scenario, "base"]}
            alternative = {r["block"]: r["end_to_end_s"] for r in eligible}
            record["speedup"] = statistics.median(base.values()) / record["end_to_end_s"]
            record["ci95_low"], record["ci95_high"] = paired_interval(base, alternative)
        rows.append(record)
    csv_table(output / "trials.csv", raw_rows)
    csv_table(output / "summary.csv", rows)
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    figures(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    summarize(parser.parse_args().evidence)
