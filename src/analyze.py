"""Aggregate trials, bootstrap paired blocks and render reproducible figures."""

import argparse
import csv
import itertools
import json
import math
import random
import statistics as stats
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from profile_stacks import plot_profiles
from verify import read_jsonl
from workload import dump

ORDER = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
LABELS = ("Baseline", "A", "B", "C", "A+B", "A+C", "B+C", "A+B+C")
COLORS = {"main": "#154e70", "short": "#497f72", "large": "#b36435"}


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(base, alt, seed=1249):
    rng = random.Random(seed)
    blocks = sorted(set(base) & set(alt))
    values = []
    for _ in range(5000):
        draws = rng.choices(blocks, k=len(blocks))
        values.append(stats.median(base[i] for i in draws) / stats.median(alt[i] for i in draws))
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values))]


def analyze(root):
    records = json.loads((root / "observations.json").read_text(encoding="utf-8"))
    results = root / "results"
    results.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for row in records:
        groups[row["scenario"], row["variant"]].append(row)
    stages, summaries, observations, effects = [], [], [], []
    for (scenario, variant), rows in groups.items():
        seconds = [row["end_to_end_s"] for row in rows]
        baseline = groups[scenario, "base"]
        current = {row["block"]: row["end_to_end_s"] for row in rows}
        paired_base = {row["block"]: row["end_to_end_s"] for row in baseline}
        median = stats.median(seconds)
        lo, hi = paired_interval(paired_base, current)
        record = {
            "scenario": scenario, "variant": variant, "n": len(rows), "clips": rows[0]["count"],
            "median_s": median, "mean_s": stats.mean(seconds),
            "sd_s": stats.stdev(seconds) if len(seconds) > 1 else 0,
            "clips_per_s": rows[0]["count"] / median,
            "speedup": stats.median(paired_base.values()) / median,
            "ci95_low": lo, "ci95_high": hi,
        }
        for field in ("process_wall_s", "ffmpeg_calls", "ffmpeg_cpu_s", "ffmpeg_sys_s",
                      "ffmpeg_voluntary_switches", "ffmpeg_involuntary_switches",
                      "ffmpeg_write_bytes", "intermediate_bytes", "max_child_rss_kib"):
            record[field] = stats.median(row[field] for row in rows)
        summaries.append(record)
        stage_groups = defaultdict(list)
        for row in rows:
            events = read_jsonl(root / "raw" / row["label"] / "ffmpeg.jsonl")
            for stage, wall in row["stages_s"].items():
                relevant = [event for event in events if event["stage"] == stage]
                cpu = [e["rusage"]["utime"] + e["rusage"]["stime"] for e in relevant]
                per_clip = [e["seconds"] for e in relevant]
                stage_groups[stage].append((wall, sum(cpu), stats.median(per_clip),
                                            sum(e["output_bytes"] for e in relevant)))
            observations.append({
                "scenario": scenario, "variant": variant, "block": row["block"], "slot": row["slot"],
                "label": row["label"], "end_to_end_s": row["end_to_end_s"],
                "process_wall_s": row["process_wall_s"], "workers": row["workers"],
                "ffmpeg_calls": row["ffmpeg_calls"], "ffmpeg_cpu_s": row["ffmpeg_cpu_s"],
                "ffmpeg_sys_s": row["ffmpeg_sys_s"],
                "voluntary_switches": row["ffmpeg_voluntary_switches"],
                "involuntary_switches": row["ffmpeg_involuntary_switches"],
                "intermediate_bytes": row["intermediate_bytes"], "write_bytes": row["ffmpeg_write_bytes"],
            })
        for stage, values in stage_groups.items():
            wall, cpu, per_clip, written = map(stats.median, zip(*values))
            stages.append({"scenario": scenario, "variant": variant, "stage": stage,
                           "median_stage_wall_s": wall, "median_total_ffmpeg_cpu_s": cpu,
                           "median_per_clip_ffmpeg_s": per_clip, "median_written_bytes": written})
    for scenario in dict.fromkeys(row["scenario"] for row in records):
        if not all((scenario, variant) in groups for variant in ORDER):
            continue
        by_block = defaultdict(dict)
        for variant in ORDER:
            for row in groups[scenario, variant]:
                by_block[row["block"]][variant] = math.log(row["end_to_end_s"])
        for size in (1, 2, 3):
            for factors in itertools.combinations("ABC", size):
                contrasts = []
                for block in by_block.values():
                    contrasts.append(sum(math.prod(1 if x in variant else -1 for x in factors) * value
                                         for variant, value in block.items()) / 4)
                effects.append({"scenario": scenario, "term": "".join(factors),
                                "mean_log_time_contrast": stats.mean(contrasts),
                                "multiplicative_time_contrast": math.exp(stats.mean(contrasts))})
    csv_write(results / "trials.csv", observations)
    csv_write(results / "ablation.csv", summaries)
    csv_write(results / "stages.csv", stages)
    if effects:
        csv_write(results / "factorial-effects.csv", effects)
    dump(results / "summary.json", {"ablation": summaries, "stages": stages, "effects": effects})
    figures(results, summaries)
    plot_profiles(root, results)


def figures(path, summaries):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#243849", "xtick.color": "#243849", "ytick.color": "#243849"})
    scenario_names = tuple(dict.fromkeys(row["scenario"] for row in summaries))
    present = [name for name in ORDER if any(row["variant"] == name for row in summaries)]
    labels = [LABELS[ORDER.index(name)] for name in present]
    fig, ax = plt.subplots(figsize=(9, 3.55), layout="constrained")
    spread = 0.72 / len(scenario_names)
    for index, scenario in enumerate(scenario_names):
        subset = {row["variant"]: row for row in summaries if row["scenario"] == scenario}
        xs = [present.index(v) + (index - (len(scenario_names) - 1) / 2) * spread for v in subset]
        ys = [r["speedup"] for r in subset.values()]
        lows = [max(0, r["speedup"] - r["ci95_low"]) for r in subset.values()]
        highs = [max(0, r["ci95_high"] - r["speedup"]) for r in subset.values()]
        ax.bar(xs, ys, width=spread * 0.89, color=COLORS[scenario], label=scenario.capitalize())
        ax.errorbar(xs, ys, yerr=[lows, highs], fmt="none", ecolor="#263846", capsize=2, lw=0.8)
    ax.set_ylabel("End-to-end speedup (×)")
    ax.set_xticks(range(len(present)), labels)
    ax.axhline(1, color="#73818a", ls="--", lw=0.9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, loc="upper left", ncol=len(scenario_names))
    fig.savefig(path / "speedup.png", dpi=200, facecolor="white")
    plt.close(fig)
    if "main" not in scenario_names:
        return
    main = {r["variant"]: r for r in summaries if r["scenario"] == "main"}
    order = [v for v in present if v in main]
    columns = [
        ("ffmpeg_cpu_s", "FFmpeg CPU time (s)"),
        ("ffmpeg_voluntary_switches", "Voluntary context switches"),
        ("ffmpeg_write_bytes", "Video bytes produced (MiB)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.7, 3), layout="constrained")
    for ax, (key, label) in zip(axes, columns):
        values = [main[v][key] / (1024 ** 2 if key.endswith("bytes") else 1) for v in order]
        ax.bar(range(len(order)), values, color="#2a6e89", width=0.7)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xticks(range(len(order)), [LABELS[ORDER.index(v)] for v in order], rotation=43, ha="right")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(path / "resources.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    analyze(parser.parse_args().evidence)
