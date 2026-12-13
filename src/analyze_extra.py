"""Summarize the filtering, core scaling, memory and integrated native experiments."""

import argparse
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

from analyze_main import load, medians, metrics_for, paired_contrast
from summarize_mechanisms import table
from verify import read_jsonl


def time_plot(x, series, x_text, y_text, path, reference=None):
    fig, ax = plt.subplots(figsize=(8.7, 3.1), layout="constrained")
    for label, values in series.items():
        ax.plot(x, values, marker="o", linewidth=2, label=label)
    if reference is not None:
        ax.axhline(reference, color="#627582", linestyle="--", linewidth=1)
    ax.set(xlabel=x_text, ylabel=y_text, xticks=x)
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=185, facecolor="white")
    plt.close(fig)


def filter_results(root, results):
    summary, contrasts = [], []
    paths = sorted(root.glob("drop-*"), key=lambda path: int(path.name.split("-")[-1]))
    for directory in paths:
        proportion = int(directory.name.split("-")[-1])
        runs = metrics_for(directory)
        summaries = medians(runs, "metadata-late")
        observed = next(x for x in summaries if x["variant"] == "metadata-early")
        actual = (1 - observed["samples_out"] / next(x for x in summaries if x["variant"] == "metadata-late")["jobs"]) * 100
        assert actual == proportion
        skipped_cpu = []
        manifest = load(directory / "input.json")
        late = [r for r in runs if r["variant"] == "metadata-late"]
        for trial in late:
            folder = directory / "raw" / trial["label"]
            rule = load(folder / "settings.json")["predicate"]
            jobs = read_jsonl(folder / "jobs.jsonl")
            durations = [(manifest["assets"][job["asset_key"]]["frames"],
                          sum(job[s][t] for s in ("self_usage", "child_usage") for t in ("utime", "stime"))) for job in jobs]
            total = sum(cpu for _, cpu in durations)
            skipped_cpu.append(sum(cpu for frames, cpu in durations if frames > rule[2]) / total)
        summary.extend(dict(row, rejected_pct=actual, skipped_media_cpu_share=statistics.median(skipped_cpu))
                       for row in summaries)
        pairs = [(cost, f"{cost}-late", f"{cost}-early") for cost in ("metadata", "decode")]
        contrasts.extend(dict(row, rejected_pct=actual, skipped_media_cpu_share=statistics.median(skipped_cpu))
                         for row in paired_contrast(runs, pairs))
    x = sorted({row["rejected_pct"] for row in contrasts})
    time_plot(x, {cost.capitalize(): [row["speedup"] for row in contrasts if row["contrast"] == cost]
                  for cost in ("metadata", "decode")}, "Rejected source clips (%)", "Early-filter speedup (×)",
              results / "filter-boundary.png", reference=1)
    table(results / "filter.csv", summary)
    table(results / "filter-contrasts.csv", contrasts)


def scaling_results(root, results):
    rows = []
    budgets = sorted(int(p.name.split("-")[-1]) for p in root.glob("cores-*"))
    for n in budgets:
        rows.extend(dict(row, cores=n) for row in medians(metrics_for(root / f"cores-{n}")))
    reference = {mode: next(row["seconds"] for row in rows if row["variant"] == mode and row["cores"] == 4)
                 for mode in ("base", "TQ", "FTQ")}
    for row in rows:
        row["speedup_from_4cores"] = reference[row["variant"]] / row["seconds"]
        row["efficiency_vs_4cores"] = row["speedup_from_4cores"] / (row["cores"] / 4)
    time_plot(budgets, {name: [row["selected_per_s"] for row in rows if row["variant"] == mode]
                        for mode, name in (("base", "Static baseline"), ("TQ", "Threads + FIFO"), ("FTQ", "All three"))},
              "Distinct guest CPU cores", "Retained output clips/s", results / "core-scaling.png")
    table(results / "scaling.csv", rows)


def large_results(root, results):
    trials = metrics_for(root)
    table(results / "large.csv", medians(trials))
    representatives = {}
    for variant in ("base", "TQ", "FTQ"):
        values = sorted((row for row in trials if row["variant"] == variant), key=lambda row: row["seconds"])
        representatives[variant] = values[len(values) // 2]
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.3), sharex=True, layout="constrained")
    names = {"base": "Static baseline", "TQ": "Threads + FIFO", "FTQ": "All three"}
    for variant, row in representatives.items():
        folder = root / "raw" / row["label"]
        start = load(folder / "run.json")["start"]
        jobs = sorted(j["end"] - start for j in read_jsonl(folder / "jobs.jsonl"))
        samples = [sample for sample in load(folder / "rss-samples.json") if sample["monotonic"] >= start]
        line, = axes[0].step([0, *jobs], range(len(jobs) + 1), where="post", label=names[variant])
        axes[1].plot([sample["monotonic"] - start for sample in samples],
                     [sample["pss_bytes"] / 2**20 for sample in samples], color=line.get_color())
    axes[0].set_ylabel("Media jobs completed")
    axes[1].set(xlabel="Batch elapsed time (s)", ylabel="Sampled tree PSS (MiB)")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(results / "large-throughput-memory.png", dpi=185, facecolor="white")
    plt.close(fig)


def area_results(root, results):
    trials = metrics_for(root)
    rows = medians(trials)
    paths = {path.name: path for path in (root / "raw").iterdir()}
    for row in rows:
        selected = [trial for trial in trials if trial["variant"] == row["variant"]]
        invocations = [sum(job["native_filter"] for job in read_jsonl(paths[trial["label"]] / "jobs.jsonl"))
                       for trial in selected]
        assert set(invocations) == ({24} if row["variant"].endswith("K") else {0})
        row["native_jobs"] = statistics.median(invocations)
    names = ["base", "F", "T", "Q", "FT", "FQ", "TQ", "FTQ"]
    pairs = [(f"native on {name}", name, "K" if name == "base" else name + "K") for name in names]
    pairs += [("complete area combination", "base", "FTQK"), ("complete area without native", "base", "FTQ")]
    table(results / "area-factorial.csv", rows)
    table(results / "area-contrasts.csv", paired_contrast(trials, pairs))


def analyze(root):
    results = root / "results"
    results.mkdir(exist_ok=True)
    for case, handler in (("filter", filter_results), ("scaling", scaling_results), ("large", large_results), ("area", area_results)):
        if (root / case).is_dir():
            handler(root / case, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    analyze(parser.parse_args().evidence)
