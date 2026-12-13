"""Recompute the supplementary comparisons and verify their raw ledgers offline."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def paired(rows, a, b, metric):
    x = {r["block"]: r[metric] for r in rows if r["variant"] == a}
    y = {r["block"]: r[metric] for r in rows if r["variant"] == b}
    check(x and x.keys() == y.keys(), "Unequal paired blocks")
    blocks = sorted(x)
    rng = random.Random(1249)
    ratios = []
    for _ in range(5000):
        draw = rng.choices(blocks, k=len(blocks))
        ratios.append(median(x[i] for i in draw) / median(y[i] for i in draw))
    ratios.sort()
    wins = sum(x[i] > y[i] for i in blocks)
    losses = sum(x[i] < y[i] for i in blocks)
    n = wins + losses
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(reference=a, variant=b, metric=metric, n=len(blocks), reference_median=median(x.values()),
                variant_median=median(y.values()), speedup=median(x.values())/median(y.values()),
                lo95=ratios[124], hi95=ratios[4874], wins=wins, losses=losses, two_sided_sign_p=p,
                min_pair=min(x[i]/y[i] for i in blocks), max_pair=max(x[i]/y[i] for i in blocks))


def selected(source, row, case):
    if case == "W2":
        return source["assets"][row["videos"][0]]["frames"] <= 48
    actual = len(row["source_gt"][0])
    check(actual == row["annotation_instances"], f"Invalid first-frame count in {row['id']}")
    return actual >= 12


def audit_run(root, part, row, source, case, canonical, recipe_commands):
    folder = root / part / "raw" / row["label"]
    run = load(folder / "run.json")
    jobs = lines(folder / "jobs.jsonl")
    output = lines(folder / "output.jsonl")
    ordered = source["rows"]
    if part == "order" and row["case"] == "shuffled":
        ids = load(root / "order" / f"permutation-{row['block']}.json")["row_ids"]
        mapping = {r["id"]: r for r in ordered}
        check(Counter(ids) == Counter(mapping.keys()), "Input permutation changed the sample set")
        ordered = [mapping[i] for i in ids]
    keep = [r for r in ordered if selected(source, r, case)]
    early = part != "order" and row["variant"] != "base"
    tasks = keep if early else ordered
    check(run["filter_order"] == ("before" if early else "after"), f"Wrong filter order in {folder}")
    check(len(jobs) == run["jobs"] == row["jobs"] == len(tasks), f"Wrong job count in {folder}")
    check(len({j["id"] for j in jobs}) == len(tasks), "Duplicate task ID")
    check(Counter(j["asset_key"] for j in jobs) == Counter(r["videos"][0] for r in tasks), "Wrong media work")
    check(len(output) == len(keep) == row["rows"], f"Wrong output count in {folder}")
    for record, wanted in zip(output, keep):
        media, = wanted["videos"]
        expected = dict(wanted, source_frames=source["assets"][media]["frames"], output_width=640, output_height=384)
        check(len(record["videos"]) == 1 and dict(record, videos=wanted["videos"]) == expected, "Changed row")
    for job in jobs:
        command = job["command"]
        # The video contract is common across policies; input, output and thread widths are controlled separately.
        recipe_commands.add(tuple(command[command.index(flag)+1] for flag in
                                  ("-map", "-vf", "-c:v", "-preset", "-crf", "-pix_fmt", "-fps_mode", "-enc_time_base")))
    check(abs(run["end"]-run["start"]-row["batch_s"]) < 1e-6, "Batch timer discrepancy")
    if part != "order":
        row["mapper_tail_s"] = run["mapping_end"] - max(job["end"] for job in jobs)
        clock = load(folder / "clock.json")
        argv = load(folder / "command.json")
        check(run["verify_inputs"] and "--verify-inputs" in argv, "Missing source integrity check")
        manual = row["variant"].split("-")[0] == "manual"
        check(("--manual-dj-filter" in argv) == manual, "Wrong manual control")
        if part == "monitor":
            off = row["variant"].endswith("-off")
            check(("--no-dj-monitor" in argv) == off and run["dj_monitor"] == (not off), "Wrong monitor mode")
        if part == "strongest":
            check(not run["dj_monitor"] and "--no-dj-monitor" in argv and run["workers"] == 6 and
                  run["threads"] == [1,1,2] and len(run["cpus"]) == 8, "Mismatched strong-baseline resources")
            if manual:
                groups = defaultdict(set)
                for job in jobs:
                    groups[job["pid"]].add(job["asset_key"])
                check(len(groups) == 6 and "lpt" in argv, "Missing six static LPT shards")
                row["partitions"] = sorted(sorted(group) for group in groups.values())
        if manual:
            check("OP [specified_numeric_field_filter] Done" in (folder/"pipeline.log").read_text(encoding="utf-8"),
                  "Upstream operator did not run")
        parts = row["before_batch_s"] + row["batch_s"] + row["after_batch_s"]
        check(abs(parts - row["process_s"]) < 1e-6 and clock["parent_start"] <= run["start"] <=
              run["end"] <= clock["parent_end"], "Process timer discrepancy")
    else:
        ends = defaultdict(list)
        for job in jobs:
            ends[job["pid"]].append(job["end"])
        last = [max(times) for times in ends.values()]
        check(len(last) == 4 and abs(max(last)-min(last)-row["tail_s"]) < 1e-6, "Worker tail discrepancy")
        departures = sum(max(last)-t for t in last)
        check(abs(departures-row["tail_idle_worker_s"]) < 1e-6, "Worker idle-tail discrepancy")
    if row["block"] == 1:
        pixels = load(folder / "decoded.json")
        check(set(pixels) == {r["id"] for r in keep}, "Incomplete decoded-frame coverage")
        if case in canonical:
            check(pixels == canonical[case], f"Pixel signatures differ from the reference for {case}")
        canonical[case] = pixels
        return len(pixels)
    return 0


def plot_order(rows, path):
    modes = ("contiguous", "lpt", "fifo")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.75), sharex=True)
    for ax, metric, label in zip(axes, ("batch_s", "tail_s"), ("Batch time (s)", "Worker finish spread (s)")):
        for offset, (case, color) in enumerate((("clustered", "#195773"), ("shuffled", "#a05023"))):
            groups = {r["block"]: {} for r in rows if r["case"] == case}
            for row in rows:
                if row["case"] == case:
                    groups[row["block"]][row["variant"]] = row[metric]
            xx = [i + (offset-.5)*.09 for i in range(len(modes))]
            for values in groups.values():
                ax.plot(xx, [values[m] for m in modes], color=color, linewidth=.65, alpha=.34, marker=".", markersize=3)
            ax.plot(xx, [median(v[m] for v in groups.values()) for m in modes], color=color,
                    linewidth=2, marker="o", markersize=4, label=case.capitalize())
        ax.set_xticks(range(3), ["Contiguous", "LPT", "FIFO"])
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.margins(x=.11, y=.12)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(root, reference):
    design = load(root / "design.json")
    sources = {case: load(root / (case+".json")) for case in ("W2", "W5")}
    canonical, historical = {}, []
    for case, source in sources.items():
        if (reference / case / "correctness.json").exists():
            old = load(reference / case / "input.json")
            digests = lambda data: {k: a["sha256"] for k, a in data["assets"].items()}
            if digests(old) == digests(source):
                reference_rows = load(reference / case / "correctness.json")
                canonical[case] = next(r["signatures"] for r in reference_rows if r["variant"] == "base")
                historical.append(case)
    out = root / "results"
    out.mkdir(exist_ok=True)
    summary, contrasts, media_commands = [], [], set()
    audit = dict(timed_trials=0, output_rows_checked=0, decoded_rows_checked=0, decoded_conditions=0,
                 compared_with_p0_inputs=historical)
    for part in ("fresh", "order", "monitor", "strongest"):
        if part not in design["parts"]:
            continue
        rows = load(root / part / "observations.json")
        process = part != "order"
        expected_cases = ("W2", "W5") if process else ("clustered", "shuffled")
        modes = {"fresh": ("base", "manual", "FT-LPT", "FTQ"), "order": ("contiguous", "lpt", "fifo"),
                 "monitor": ("manual-on", "manual-off", "FTQ-on", "FTQ-off"),
                 "strongest": ("manual-native-lpt", "manual-pipe-lpt", "FTQ")}[part]
        expected_keys = {(c, b, v) for c in expected_cases for b in range(1, design["repeats"]+1) for v in modes}
        keys = [(row["case"], row["block"], row["variant"]) for row in rows]
        check(len(keys) == len(expected_keys) and set(keys) == expected_keys, f"Incomplete design for {part}")
        for row in rows:
            case = row["case"] if process else "W2"
            decoded = audit_run(root, part, row, sources[case], case, canonical, media_commands)
            audit["timed_trials"] += 1
            audit["output_rows_checked"] += row["rows"]
            audit["decoded_rows_checked"] += decoded
            audit["decoded_conditions"] += row["block"] == 1
        for case in expected_cases:
            case_rows = [r for r in rows if r["case"] == case]
            if part == "strongest":
                for block in range(1, design["repeats"]+1):
                    partitions = [r["partitions"] for r in case_rows if r["block"] == block and "partitions" in r]
                    check(len(partitions) == 2 and partitions[0] == partitions[1], "Manual LPT partition mismatch")
            metrics = (("batch_s", "process_s", "before_batch_s", "after_batch_s", "integrity_s", "filter_s", "mapper_tail_s")
                       if process else ("batch_s", "tail_s", "tail_idle_worker_s", "cpu_s"))
            for mode in modes:
                group = [r for r in case_rows if r["variant"] == mode]
                for metric in metrics:
                    summary.append(dict(part=part, case=case, variant=mode, metric=metric, n=len(group),
                                        median=median(r[metric] for r in group)))
            pairs = {"fresh": [(m, "FTQ") for m in ("base", "manual", "FT-LPT")],
                     "order": [("contiguous", "fifo"), ("lpt", "fifo"), ("contiguous", "lpt")],
                     "monitor": [("manual-on", "FTQ-on"), ("manual-off", "FTQ-off"),
                                 ("manual-on", "manual-off"), ("FTQ-on", "FTQ-off")],
                     "strongest": [("manual-native-lpt","FTQ"), ("manual-pipe-lpt","FTQ"),
                                   ("manual-native-lpt","manual-pipe-lpt")]}[part]
            for a, b in pairs:
                for metric in (("batch_s", "process_s") if process else ("batch_s",)):
                    contrasts.append(dict(part=part, case=case, **paired(case_rows, a, b, metric)))
        if part == "order":
            plot_order(rows, out / "order-sensitivity.png")
    if audit["timed_trials"]:
        check(len(media_commands) == 1, "Media encoding contract changed across trials")
        save_csv(out / "medians.csv", summary)
        save_csv(out / "contrasts.csv", contrasts)
    if "guards" in design["parts"]:
        guards = load(root / "guards" / "results.json")
        check(len(guards) == 8 and all(g["passed"] for g in guards), "Missing runtime guard checks")
        audit["guard_cases"] = len(guards)
    cameras = defaultdict(list)
    for row in sources["W5"]["rows"]:
        cameras[row["source_sequence"]].append(selected(sources["W5"], row, "W5"))
    save_csv(out / "selection-by-sequence.csv", [dict(sequence=k, input=len(v), retained=sum(v)) for k,v in cameras.items()])
    audit["passed"] = True
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1] / "evidence" / "main")
    args = parser.parse_args()
    main(args.evidence, args.reference)
