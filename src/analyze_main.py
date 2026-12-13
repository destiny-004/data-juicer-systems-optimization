"""Audit scheduler evidence, then aggregate timed blocks and render job timelines."""

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from analyze import paired_interval
from summarize_mechanisms import table
from verify import read_jsonl
from workload import dump

FACTORS = "FTQ"
BOX_COLORS = ("#1d5a7d", "#348776", "#bc783e", "#84588a")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_trial(folder):
    run = load(folder / "run.json")
    jobs = read_jsonl(folder / "jobs.jsonl")
    output = read_jsonl(folder / "output.jsonl")
    if len(jobs) != run["jobs"] or len({job["id"] for job in jobs}) != run["jobs"]:
        raise ValueError(f"Missing or repeated jobs in {folder}")
    if len(output) != run["samples_out"] or len({row["id"] for row in output}) != len(output):
        raise ValueError(f"Incorrect output manifest in {folder}")
    path = folder / "timeline.json"
    trace = load(path) if path.is_file() else None
    return run, jobs, trace


def accounting(run, jobs, trace):
    worker_jobs = defaultdict(list)
    for job in jobs:
        worker_jobs[job["pid"]].append(job)
    first = min(job["start"] for job in jobs)
    last = max(job["end"] for job in jobs)
    ends = {pid: max(job["end"] for job in group) for pid, group in worker_jobs.items()}
    starts = {pid: min(job["start"] for job in group) for pid, group in worker_jobs.items()}
    busy = {pid: sum(job["end"] - job["start"] for job in group) for pid, group in worker_jobs.items()}
    metrics = {"first_media_s": first - run["mapping_start"], "media_span_s": last - first,
               "finish_skew_s": last - min(ends.values()), "last_worker_busy_s": busy[max(ends, key=ends.get)],
               "max_worker_busy_s": max(busy.values()), "idle_tail_worker_s": sum(last - end for end in ends.values()),
               "idle_inside_worker_s": sum(ends[p] - starts[p] - busy[p] for p in busy),
               "tail_to_map_return_s": run["mapping_end"] - last}
    for key in ("nvcsw", "nivcsw"):
        worker_switches = sum(job["self_usage"][key] for job in jobs)
        child_switches = sum(job["child_usage"][key] for job in jobs)
        metrics[f"media_worker_{key}"] = worker_switches
        metrics[f"media_reaped_child_{key}"] = child_switches
        metrics[f"media_job_sum_{key}"] = worker_switches + child_switches
        metrics[f"whole_waited_tree_{key}"] = run["self_usage"][key] + run["child_usage"][key]
    if trace is None:
        return metrics
    ranks = {worker["rank"]: worker for worker in trace["workers"]}
    messages = {item["id"]: item for item in trace["messages"]}
    assert len(messages) == len(trace["messages"]) == len(jobs)
    replies = trace["all_results_received"]
    latest_join = max(worker["joined"] for worker in ranks.values())
    for job in jobs:
        msg = messages[job["id"]]
        worker = ranks[msg["rank"]]
        assert worker["pid"] == job["pid"]
        seq = [run["mapping_start"], trace["planning_start"], trace["launch_start"], worker["ready"],
               worker["ready_observed"], msg["parent_sent"], msg["worker_received"], job["ready"], job["start"],
               job["end"], msg["worker_replied"], msg["parent_received"], replies, worker["stop_sent"],
               worker["stop_received"], worker["joined"], latest_join, run["mapping_end"]]
        if any(left > right for left, right in zip(seq, seq[1:])):
            raise ValueError(f"Invalid causal order for {job['id']}: {seq}")
    for worker in ranks.values():
        group = worker_jobs[worker["pid"]]
        ordered = sorted(group, key=lambda job: job["ready"])
        assert all(a["end"] <= b["ready"] for a, b in zip(ordered, ordered[1:]))
        for key in ("nvcsw", "nivcsw"):
            worker_job_scope = sum(job["self_usage"][key] for job in group)
            child_job_scope = sum(job["child_usage"][key] for job in group)
            assert worker_job_scope <= worker["usage"]["worker"][key]
            assert child_job_scope == worker["usage"]["children"][key]
    for key in ("nvcsw", "nivcsw"):
        assert metrics[f"media_job_sum_{key}"] <= metrics[f"whole_waited_tree_{key}"]
    metrics.update(media_to_all_replies_s=replies - last, replies_to_last_join_s=latest_join - replies,
                   join_to_map_return_s=run["mapping_end"] - latest_join,
                   stop_ack_skew_s=max(worker["stop_received"] for worker in ranks.values()) -
                   min(worker["stop_received"] for worker in ranks.values()),
                   join_skew_s=latest_join - min(worker["joined"] for worker in ranks.values()))
    return metrics


def metrics_for(group):
    obs = load(group / "observations.json")
    updated = []
    for row in obs:
        folder = group / "raw" / row["label"]
        trial, jobs, trace = read_trial(folder)
        metrics = accounting(trial, jobs, trace)
        item = {k: row[k] for k in ("label", "case", "variant", "block", "seconds", "workers", "jobs", "cpu_s", "samples_out")}
        item.update(metrics, filter_s=trial["filter_s"], videos_per_s=trial["jobs"] / trial["seconds"],
                    selected_per_s=trial["samples_out"] / trial["seconds"])
        sample_file = folder / "rss-samples.json"
        if sample_file.is_file():
            samples = load(sample_file)
            item.update(peak_tree_pss_mib=max(s["pss_bytes"] for s in samples) / 2**20,
                        peak_tree_rss_mib=max(s["rss_bytes"] for s in samples) / 2**20,
                        memory_samples=len(samples))
        updated.append(item)
    return updated


def medians(runs, baseline="base"):
    groups = defaultdict(list)
    for run in runs:
        groups[run["variant"]].append(run)
    reference = {row["block"]: row["seconds"] for row in groups[baseline]}
    result = []
    for variant, rows in groups.items():
        times = {row["block"]: row["seconds"] for row in rows}
        low, high = paired_interval(reference, times)
        row = {key: statistics.median(trial[key] for trial in rows) for key in rows[0]
               if key not in ("block", "label", "case", "variant")}
        row.update(case=rows[0]["case"], variant=variant, n=len(rows), reference=baseline,
                   seconds_stdev=statistics.stdev(times.values()) if len(times) > 1 else 0,
                   speedup=statistics.median(reference.values()) / row["seconds"], lo95=low, hi95=high)
        result.append(row)
    return result


def paired_contrast(runs, compare):
    times = defaultdict(dict)
    for run in runs:
        times[run["variant"]][run["block"]] = run["seconds"]
    table_rows = []
    for name, a, b in compare:
        lo, hi = paired_interval(times[a], times[b])
        table_rows.append({"contrast": name, "case": runs[0]["case"], "reference": a, "variant": b,
                           "speedup": statistics.median(times[a].values()) / statistics.median(times[b].values()),
                           "lo95": lo, "hi95": hi, "n": len(times[a])})
    return table_rows


def interactions(runs):
    times = defaultdict(dict)
    for run in runs:
        times[run["block"]][run["variant"]] = run["seconds"]

    def label(enabled):
        return "".join(letter for letter in FACTORS if letter in enabled) or "base"

    def score(block, left, right, other):
        a, b = set(other) | {left}, set(other) | {right}
        return math.log(block[label(a)] * block[label(b)] / (block[label(other)] * block[label(a | b)]))

    series = {}
    for a, b in combinations(FACTORS, 2):
        c = next(iter(set(FACTORS) - {a, b}))
        series[f"{a}{b}|{c}=0"] = [score(row, a, b, ()) for row in times.values()]
        series[f"{a}{b}|{c}=1"] = [score(row, a, b, (c,)) for row in times.values()]
    series["FTQ / independent singles"] = [math.log(math.prod(row[letter] for letter in FACTORS) /
                                                       (row["base"]**2 * row["FTQ"])) for row in times.values()]
    result = []
    for contrast, values in series.items():
        rng = random.Random(220)
        draws = sorted(math.exp(statistics.mean(rng.choices(values, k=len(values)))) for _ in range(10000))
        result.append({"case": runs[0]["case"], "interaction": contrast, "estimate": math.exp(statistics.mean(values)),
                       "lo95": draws[249], "hi95": draws[9749], "n": len(values)})
    return result


def audit(folder):
    result = []
    for trial in sorted(folder.iterdir()):
        if not trial.is_dir():
            continue
        run, jobs, trace = read_trial(trial)
        metrics = accounting(run, jobs, trace)
        mismatch = [dict(id=job["id"], counter=k, wait4=job["wait4_usage"][k], children=job["child_usage"][k])
                    for job in jobs for k in ("nvcsw", "nivcsw") if job["wait4_usage"][k] != job["child_usage"][k]]
        result.append({"mode": trial.name, "compared_children": len(jobs), "difference_count": len(mismatch),
                       "counter_differences": mismatch, **metrics})
    return result


def timeline(figure_dir, group, runs):
    contenders = ("base", "pipe-lpt", "Q")
    reference = sorted((r for r in runs if r["variant"] == "base"), key=lambda row: row["seconds"])
    block = reference[len(reference) // 2]["block"]
    selected = [next(r for r in runs if r["block"] == block and r["variant"] == variant) for variant in contenders]
    manifest = load(group / "input.json")
    times = []
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.8), sharex=True, layout="constrained")
    for ax, mode, title in zip(axes, selected, ("Fixed contiguous shards", "Fixed LPT shards", "Shared FIFO queue")):
        run, jobs, trace = read_trial(group / "raw" / mode["label"])
        zero = run["mapping_start"]
        final = max(job["end"] for job in jobs) - zero
        mapper = run["mapping_end"] - zero
        joined = max(item["joined"] for item in trace["workers"]) - zero
        workers = {item["pid"]: item for item in trace["workers"]}
        grouped = defaultdict(list)
        for job in jobs:
            grouped[job["pid"]].append(job)
        for pid, group_jobs in grouped.items():
            worker = workers[pid]
            rank = worker["rank"]
            spans = [(job["start"] - zero, job["end"] - job["start"]) for job in group_jobs]
            colors = [BOX_COLORS[int(manifest["assets"][job["asset_key"]]["cohort"])] for job in group_jobs]
            first = worker["ready"] - zero
            last = max(job["end"] for job in group_jobs) - zero
            end = worker["joined"] - zero
            ax.broken_barh([(first, end - first)], (rank - .32, .64), facecolors="#e7edf0", zorder=1)
            if last < final:
                ax.broken_barh([(last, final - last)], (rank - .32, .64), hatch="////", linewidth=.25,
                               facecolors="#f1e9da", edgecolors="#a48a66", zorder=2)
            ax.broken_barh(spans, (rank - .32, .64), facecolors=colors, zorder=3)
            for job in group_jobs:
                times.append({"mode": mode["variant"], "block": block, "rank": rank, "pid": pid, "id": job["id"],
                              "asset_key": job["asset_key"], "start_s": job["start"] - zero, "end_s": job["end"] - zero,
                              "worker_ready_s": first, "worker_last_job_s": last, "worker_joined_s": end,
                              "all_media_complete_s": final, "mapper_return_s": mapper})
        ax.axvline(final, color="#844b54", linestyle="--", linewidth=1)
        ax.axvspan(joined, mapper, color="#8ca5bd", alpha=.28)
        ax.set_yticks(range(4), [f"W{index}" for index in range(4)])
        ax.invert_yaxis()
        ax.set_title(f"{title}    Last media {final:.2f}s    Mapper return {mapper:.2f}s", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=.16)
    axes[-1].set_xlabel("Seconds since Data-Juicer mapper start")
    labels = ("12 frames", "24 frames", "48 frames", "84 frames")
    handles = [Patch(color=color, label=label) for color, label in zip(BOX_COLORS, labels)]
    handles.append(Patch(facecolor="#f1e9da", hatch="////", edgecolor="#a48a66", label="Idle tail"))
    axes[0].legend(handles=handles, ncol=5, loc="lower right", bbox_to_anchor=(1, 1.20), fontsize=8, frameon=False)
    fig.savefig(figure_dir / "w2-worker-timeline.png", dpi=185, facecolor="white")
    plt.close(fig)
    table(figure_dir / "w2-worker-timeline.csv", times)


def thread_validation(study):
    runs = load(study / "joint" / "observations.json")
    for row in runs:
        run, jobs, trace = read_trial(study / "joint" / "raw" / row["label"])
        derived = accounting(run, jobs, trace)
        assert derived["media_job_sum_nvcsw"] == row["voluntarily_switched"]
        assert derived["media_job_sum_nivcsw"] == row["involuntarily_switched"]
        assert math.isclose(derived["finish_skew_s"], row["drain_tail_s"], abs_tol=1e-10)
    return {"runs_checked": len(runs), "same_job_switch_and_last_media_counts": True,
            "scope": "per-job worker deltas plus reaped FFmpeg deltas; last media end per PID"}


def check_partitions(group, trials):
    def shards(row):
        workers = defaultdict(list)
        for job in read_jsonl(group / "raw" / row["label"] / "jobs.jsonl"):
            workers[job["pid"]].append(job["id"])
        return sorted(sorted(ids) for ids in workers.values())

    indexed = {(row["variant"], row["block"]): row for row in trials}
    pairs = [("hf-static", "base")]
    if group.name == "W2":
        pairs.append(("hf-lpt", "pipe-lpt"))
    count = 0
    for a, b in pairs:
        for block in sorted({row["block"] for row in trials}):
            if shards(indexed[a, block]) != shards(indexed[b, block]):
                raise ValueError(f"Fixed shards differ for {group.name} / block {block} / {a} versus {b}")
            count += 1
    return count


def priority(root, thread_study=None):
    results = root / "results"
    results.mkdir(exist_ok=True)
    trials, summaries, contrasts, effects = [], [], [], []
    checked_shards = 0
    for case in load(root / "design.json")["cases"]:
        group = root / case
        runs = metrics_for(group)
        checked_shards += check_partitions(group, runs)
        trials.extend(runs)
        summaries.extend(medians(runs))
        effects.extend(interactions(runs))
        pairs = [("framework changes, contiguous", "hf-static", "base"), ("same-executor scheduling", "base", "Q"),
                 ("all optimizations", "base", "FTQ"), ("all vs Data-Juicer fixed", "hf-static", "FTQ"),
                 ("all vs Data-Juicer auto", "hf-auto", "FTQ"), ("threads after queue", "Q", "TQ"),
                 ("threads after filter and queue", "FQ", "FTQ"), ("queue and threads after filter", "F", "FTQ")]
        if case == "W2":
            pairs.extend([("framework changes, LPT", "hf-lpt", "pipe-lpt"), ("same-executor static LPT", "base", "pipe-lpt"),
                          ("same-executor FIFO vs LPT", "pipe-lpt", "Q"), ("same-executor cost vs FIFO", "Q", "pipe-cost"),
                          ("all vs same-executor LPT", "pipe-lpt", "FTQ"),
                          ("replicate original comparison", "hf-static", "prior-queue"),
                          ("queue implementations", "prior-queue", "Q")])
            timeline(results, group, runs)
        contrasts.extend(paired_contrast(runs, pairs))
    table(results / "trials.csv", trials)
    table(results / "factorial.csv", summaries)
    table(results / "contrasts.csv", contrasts)
    table(results / "interactions.csv", effects)
    report = {"usage_audit": audit(root / "usage-audit"), "timed_trials": len(trials), "conditions": len(summaries),
              "equal_static_partition_run_pairs": checked_shards}
    if thread_study is not None:
        report["joint_thread_evidence"] = thread_validation(thread_study)
    dump(results / "audit.json", report)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--thread-study", type=Path)
    parser.add_argument("--strict-counters", action="store_true")
    args = parser.parse_args()
    priority(args.evidence, args.thread_study)
    if args.strict_counters and any(row["difference_count"] for row in load(args.evidence / "results/audit.json")["usage_audit"]):
        raise SystemExit("Counter discrepancies are recorded in results/audit.json")
