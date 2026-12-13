"""Paired controls for process startup, manual operator ordering and input order."""

import argparse
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from measure import ENV, FILTERS, JOINT, TUNED, Variant, trial
from checks import validate
from data_juicer.core.monitor import Monitor
from experiment import command_output, cpu_budget
from policy import Predicate
from prepare import ROOT, build_isolated as build
from recipe_cli import SpecifiedNumericFieldFilter
from verify import read_jsonl
from workload import dump, ffmpeg, sha256

HERE = Path(__file__).resolve().parent
FRESH = {
    "base": (TUNED, ("--dispatch-policy", "contiguous")),
    "manual": (JOINT, ("--pushdown", "--manual-dj-filter")),
    "manual-native-lpt": (JOINT, ("--pushdown", "--manual-dj-filter", "--schedule", "lpt")),
    "manual-pipe-lpt": (JOINT, ("--pushdown", "--manual-dj-filter", "--dispatch-policy", "lpt")),
    "FT-LPT": (JOINT, ("--pushdown", "--dispatch-policy", "lpt")),
    "FTQ": (JOINT, ("--pushdown", "--dispatch-policy", "fifo")),
}
POLICIES = ("contiguous", "lpt", "fifo")
MONITOR_MODES = {f"{name}-{suffix}": (name, enabled) for name in ("manual", "FTQ")
                 for suffix, enabled in (("on", True), ("off", False))}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_rows(source, output, rule):
    expected = []
    for row in source["rows"]:
        asset = source["assets"][row["videos"][0]]
        record = dict(row, source_frames=asset["frames"], output_width=640, output_height=384)
        if rule.matches(record):
            expected.append(record)
    delivered = read_jsonl(output)
    if len(delivered) != len(expected):
        raise ValueError("Incorrect number of output rows")
    for row, ref in zip(delivered, expected):
        if len(row["videos"]) != 1 or dict(row, videos=ref["videos"]) != ref:
            raise ValueError(f"Changed annotation, identity or row order for {ref['id']}")
    return len(delivered)


def check_pixels(folder, manifest, output, rule, signatures):
    rows, _ = validate(manifest, output / "output.jsonl", rule)
    if signatures is not None and rows != signatures:
        raise ValueError(f"Changed decoded pixels for {folder}")
    dump(folder / "decoded.json", rows)
    return rows


def command(manifest, output, cpus, rule, slots, flags):
    workers, threads = slots
    return ["taskset", "-c", ",".join(map(str, cpus)), sys.executable, str(HERE / "recipe_cli.py"),
            "--input", str(manifest), "--output", str(output), "--cpus", *map(str, cpus),
            "--workers", str(workers), "--threads", *map(str, threads), "--predicate", *map(str, rule),
            "--verify-inputs", *flags]


def fresh_trial(folder, manifest, output, cpus, rule, key, monitor):
    folder.mkdir(parents=True)
    slots, flags = FRESH[key]
    if not monitor:
        flags = (*flags, "--no-dj-monitor")
    argv = command(manifest, output, cpus, rule, slots, flags)
    dump(folder / "command.json", argv)
    with (folder / "pipeline.log").open("w", encoding="utf-8") as sink:
        start = time.monotonic()
        completed = subprocess.run(argv, env=dict(os.environ, **ENV), stdout=sink, stderr=subprocess.STDOUT)
        end = time.monotonic()
    if completed.returncode:
        raise RuntimeError((folder / "pipeline.log").read_text(encoding="utf-8")[-3000:])
    run = load(output / "run.json")
    if not start <= run["start"] <= run["end"] <= end:
        raise ValueError("Outer and inner clocks are inconsistent")
    for name in ("run.json", "output.jsonl", "jobs.jsonl", "timeline.json"):
        if (output / name).exists():
            shutil.copy2(output / name, folder / name)
    times = dict(parent_start=start, parent_end=end, process_s=end-start, batch_s=run["seconds"],
                 before_batch_s=run["start"]-start, after_batch_s=end-run["end"], integrity_s=run["integrity_s"],
                 jobs=run["jobs"], filter_s=run["filter_s"])
    dump(folder / "clock.json", times)
    return times


def process_comparison(root, scratch, inputs, cpus, repeats, seed, modes):
    signatures, results = {}, []
    sources = {case: load(path) for case, path in inputs.items()}
    rng = random.Random(seed)
    for block in range(1, repeats + 1):
        pairs = [(case, mode) for case in inputs for mode in modes]
        for position, (case, mode) in enumerate(rng.sample(pairs, len(pairs)), 1):
            label = f"{case}-r{block:02d}-s{position:02d}-{mode}"
            folder, output = root / "raw" / label, scratch / label
            rule = Predicate(*FILTERS[case])
            recipe, monitor = modes[mode]
            row = fresh_trial(folder, inputs[case], output, cpus, FILTERS[case], recipe, monitor)
            count = check_rows(sources[case], output / "output.jsonl", rule)
            expected_jobs = len(sources[case]["rows"]) if recipe == "base" else count
            if row["jobs"] != expected_jobs or len(read_jsonl(output / "jobs.jsonl")) != expected_jobs:
                raise ValueError(f"Unexpected executed job count in {label}")
            if block == 1:
                signatures[case] = check_pixels(folder, inputs[case], output, rule, signatures.get(case))
            results.append(dict(case=case, block=block, position=position, variant=mode, rows=count, label=label, **row))
            dump(root / "observations.json", results)
            print(f"{label}  process {row['process_s']:.3f}s  batch {row['batch_s']:.3f}s", flush=True)
            shutil.rmtree(output)


def order_comparison(root, scratch, manifest, cpus, repeats, seed):
    source = load(manifest)
    expected_ids = sorted(row["id"] for row in source["rows"])
    rng = random.Random(seed)
    results, signatures = [], None
    rule = Predicate(*FILTERS["W2"])
    root.mkdir(parents=True)
    for block in range(1, repeats + 1):
        permutation_seed = seed + 1000 + block
        mixed = dict(source, rows=list(source["rows"]))
        random.Random(permutation_seed).shuffle(mixed["rows"])
        ordered_ids = [row["id"] for row in mixed["rows"]]
        if sorted(ordered_ids) != expected_ids or ordered_ids == [row["id"] for row in source["rows"]]:
            raise ValueError("Permutation changed the sample set or failed to reorder it")
        test_input = scratch / f"W2-shuffle-{block}.json"
        dump(test_input, mixed)
        dump(root / f"permutation-{block}.json", {"seed": permutation_seed, "row_ids": ordered_ids})
        pairs = [(order, policy) for order in ("clustered", "shuffled") for policy in POLICIES]
        for position, (order, policy) in enumerate(rng.sample(pairs, len(pairs)), 1):
            label = f"order-r{block:02d}-s{position:02d}-{order}-{policy}"
            folder = root / "raw" / label
            path, data = (manifest, source) if order == "clustered" else (test_input, mixed)
            row, output = trial(folder, scratch, path, cpus, Variant(policy, "pipe-" + policy), label, FILTERS["W2"])
            count = check_rows(data, output / "output.jsonl", rule)
            if row["jobs"] != len(expected_ids):
                raise ValueError("The order comparison requires identical media work")
            if block == 1:
                signatures = check_pixels(folder, path, output, rule, signatures)
            last = list(row["worker_ends"].values())
            results.append(dict(case=order, block=block, position=position, variant=policy, label=label,
                                batch_s=row["seconds"], jobs=row["jobs"], rows=count, cpu_s=row["cpu_s"],
                                tail_s=max(last)-min(last), tail_idle_worker_s=sum(max(last)-value for value in last)))
            dump(root / "observations.json", results)
            shutil.rmtree(output)


def guard_controls(root, scratch, manifest, cpus):
    source = load(manifest)
    # Select one kept and one rejected row; both inputs are genuine clips from W2.
    selected = [next(row for row in source["rows"] if source["assets"][row["videos"][0]]["frames"] == count)
                for count in (12, 84)]
    assets = {row["videos"][0]: source["assets"][row["videos"][0]] for row in selected}
    base = dict(source, rows=selected, assets=assets)
    root.mkdir(parents=True)
    rule = ("source_frames", "le", 48)
    signatures = None
    cases = [("late", [], "after", 2), ("early", ["--pushdown"], "before", 1),
             ("expose", ["--pushdown", "--expose-intermediate"], "after", 2),
             ("unvalidated", ["--pushdown"], "after", 2),
             ("written-field", ["--pushdown"], "after", 2),
             ("all-rejected", ["--pushdown"], "before", 0),
             ("changed-early", ["--pushdown"], "rejected", 0), ("changed-late", [], "rejected", 0)]
    results = []
    for name, flags, order, jobs in cases:
        data = dict(base, assets={key: dict(asset) for key, asset in assets.items()})
        rejected = data["assets"][selected[1]["videos"][0]]
        test_rule = rule
        if name == "unvalidated":
            rejected.pop("prepared_valid")
        if name == "written-field":
            test_rule = ("output_width", "ge", 600)
        if name == "all-rejected":
            test_rule = ("source_frames", "le", 0)
        if order == "rejected":
            damaged = scratch / (name + ".mp4")
            raw = Path(rejected["path"]).read_bytes()
            damaged.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            rejected["path"] = str(damaged)
        path, output = scratch / (name+".json"), scratch / ("guard-"+name)
        dump(path, data)
        cmd = command(path, output, cpus, test_rule, TUNED, ["--dispatch-policy", "fifo", *flags])
        proc = subprocess.run(cmd, env=dict(os.environ, **ENV), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        (root / (name+".log")).write_text(proc.stdout, encoding="utf-8")
        if order == "rejected":
            if proc.returncode == 0 or "Media bytes differ" not in proc.stdout or any((output / "media").glob("*.mp4")):
                raise ValueError(f"Fail-fast integrity check failed for {name}")
            rows = 0
        else:
            if proc.returncode:
                raise RuntimeError(proc.stdout[-2000:])
            actual = load(output / "run.json")
            if (actual["filter_order"], actual["jobs"]) != (order, jobs) or len(list((output / "media").glob("*.mp4"))) != jobs:
                raise ValueError(f"Wrong media retention for {name}")
            rows = check_rows(data, output / "output.jsonl", Predicate(*test_rule))
            pixels, _ = validate(path, output / "output.jsonl", Predicate(*test_rule))
            if test_rule == rule:
                if signatures is not None and signatures != pixels:
                    raise ValueError(f"Different guard output for {name}")
                signatures = pixels
        results.append(dict(case=name, order=order, jobs=jobs, rows=rows, exit=proc.returncode, passed=True))
    dump(root / "results.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17301)
    parts = ("fresh", "order", "guards", "monitor")
    parser.add_argument("--parts", nargs="+", choices=parts, default=list(parts))
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.parts)) != len(args.parts):
        parser.error("Use a positive repeat count and unique part names")
    root = args.evidence.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cpus = cpu_budget(8)
    inputs = {case: build(case, 4) for case in FILTERS}
    upstream_file = Path(inspect.getsourcefile(SpecifiedNumericFieldFilter))
    info = dict(seed=args.seed, repeats=args.repeats, parts=args.parts, cpus=cpus, python=sys.version,
                data_juicer=version("py-data-juicer"), native_filter_file=upstream_file.name,
                native_filter_sha256=sha256(upstream_file), ffmpeg=command_output([ffmpeg(), "-version"]),
                monitor_file_sha256=sha256(Path(inspect.getsourcefile(Monitor))),
                env=ENV, page_cache="media read and SHA-256 checked before timed trials; warm cache",
                source_digests={case: sha256(path) for case, path in inputs.items()})
    dump(root / "design.json", info)
    for case, path in inputs.items():
        shutil.copy2(path, root / (case+".json"))
        for asset in load(path)["assets"].values():
            if sha256(Path(asset["path"])) != asset["sha256"]:
                raise ValueError(f"Input hash mismatch in {case}")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="review-", dir=runs) as temporary:
        scratch = Path(temporary)
        if "fresh" in args.parts:
            process_comparison(root / "fresh", scratch, inputs, cpus, args.repeats, args.seed,
                               {name: (name, True) for name in ("base", "manual", "FT-LPT", "FTQ")})
        if "order" in args.parts:
            order_comparison(root / "order", scratch, inputs["W2"], cpus, args.repeats, args.seed+1)
        if "guards" in args.parts:
            guard_controls(root / "guards", scratch, inputs["W2"], cpus)
        if "monitor" in args.parts:
            process_comparison(root / "monitor", scratch, inputs, cpus, args.repeats, args.seed+2, MONITOR_MODES)


if __name__ == "__main__":
    main()
