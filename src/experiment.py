"""Blocked-randomized experiments, raw evidence export and correctness checks."""

import argparse
import gzip
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from verify import prove_padding, read_jsonl, validate
from workload import SCENARIOS, dump, ffmpeg, prepare, work_root

VARIANTS = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
SCRIPT = Path(__file__).resolve().with_name("pipeline.py")
ENV_LIMITS = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")


def cpu_budget(limit):
    available = os.sched_getaffinity(0)
    cores = {}
    for cpu in sorted(available):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topology / filename).read_text().strip()
                    for filename in ("physical_package_id", "core_id"))
        cores.setdefault(key, cpu)
    if len(cores) < limit:
        raise RuntimeError(f"Requested {limit} distinct cores, only {len(cores)} visible")
    return list(cores.values())[:limit]


def command_output(command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, check=False)
    except FileNotFoundError:
        return {"exit": 127, "output": f"{command[0]} is not installed"}
    return {"exit": result.returncode, "output": result.stdout}


def run_trial(args, scratch, raw, cpus, scenario, variant, workers, label, before=None):
    raw.mkdir(parents=True)
    trial = scratch / raw.parent.name / raw.name
    trial.parent.mkdir(parents=True, exist_ok=True)
    manifest = work_root() / "inputs" / scenario / "manifest.json"
    command = [
        sys.executable, str(SCRIPT), "--input", str(manifest), "--output", str(trial),
        "--variant", variant, "--workers", str(workers), "--cpus", ",".join(map(str, cpus)),
    ]
    if before:
        command = before + command
    env = dict(os.environ, **ENV_LIMITS, TMPDIR=str(scratch / "tmp"))
    # The worker process gets the same CPU mask before any imports or libraries start.
    command = ["taskset", "-c", ",".join(map(str, cpus)), *command]
    dump(raw / "command.json", {"command": command, "env": ENV_LIMITS, "label": label})
    start = time.perf_counter()
    with (raw / "pipeline.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
    cold = time.perf_counter() - start
    for name in ("run.json", "ffmpeg.jsonl", "output.jsonl"):
        shutil.copy2(trial / name, raw / name)
    row = json.loads((raw / "run.json").read_text(encoding="utf-8"))
    row.update(label=label, process_wall_s=cold, observed_load_avg=list(os.getloadavg()))
    events = read_jsonl(raw / "ffmpeg.jsonl")
    expected = row["count"] * (1 if "A" in variant else 2)
    if len(events) != expected:
        raise RuntimeError(f"{label}: expected {expected} FFmpeg calls, saw {len(events)}")
    row["ffmpeg_calls"] = len(events)
    row["ffmpeg_cpu_s"] = sum(e["rusage"]["utime"] + e["rusage"]["stime"] for e in events)
    row["ffmpeg_sys_s"] = sum(e["rusage"]["stime"] for e in events)
    row["ffmpeg_voluntary_switches"] = sum(e["rusage"]["nvcsw"] for e in events)
    row["ffmpeg_involuntary_switches"] = sum(e["rusage"]["nivcsw"] for e in events)
    row["ffmpeg_write_bytes"] = sum(e["output_bytes"] for e in events)
    row["intermediate_bytes"] = sum(e["output_bytes"] for e in events if e["stage"] == "scale")
    dump(raw / "run.json", row)
    print(f"{label:24s} {row['end_to_end_s']:.3f} s  {row['ffmpeg_cpu_s']:.2f} CPU-s", flush=True)
    return trial, row


def warm_inputs(manifest):
    for row in manifest["records"]:
        with open(row["videos"][0], "rb") as stream:
            while stream.read(1024 * 1024):
                pass


def profile(args, scratch, root, cpus, workers, variant):
    if not shutil.which("perf"):
        return {"state": "missing perf"}
    report = root / "profile" / variant
    report.mkdir(parents=True)
    perf_stat = report / "perf-stat.csv"
    events = "task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,cache-misses,branch-misses"
    stat_cmd = ["perf", "stat", "--no-big-num", "-x", ";", "-o", str(perf_stat), "-e", events, "--"]
    state = {}
    try:
        trial, _ = run_trial(args, scratch, report / "metrics", cpus, "main", variant, workers,
                             f"perf-stat-{variant}", stat_cmd)
        shutil.rmtree(trial)
        state["stat"] = "captured"
    except subprocess.CalledProcessError as error:
        state["stat"] = str(error)
    data = scratch / f"perf-{variant}.data"
    record_cmd = ["perf", "record", "-q", "-e", "cpu-clock:u", "-F", "99", "--call-graph",
                  "dwarf,4096", "-o", str(data), "--"]
    try:
        trial, _ = run_trial(args, scratch, report / "sampling", cpus, "main", variant, workers,
                             f"perf-record-{variant}", record_cmd)
        shutil.rmtree(trial)
        text = command_output(["perf", "report", "-i", str(data), "--stdio", "--no-children",
                               "--sort", "comm,dso,symbol", "--percent-limit", "0.5"])
        (report / "perf-report.txt").write_text(text["output"], encoding="utf-8")
        with gzip.open(report / "stacks.txt.gz", "wb") as stack_file:
            process = subprocess.Popen(["perf", "script", "-i", str(data)], stdout=subprocess.PIPE)
            with process.stdout:
                shutil.copyfileobj(process.stdout, stack_file)
            state["script_exit"] = process.wait()
        state["record"] = text["exit"]
    except subprocess.CalledProcessError as error:
        state["record"] = str(error)
    return state


def run(args):
    root = args.evidence.resolve()
    root.mkdir(parents=True, exist_ok=False)
    scratch = work_root() / "runs" / f"{root.name}-{time.time_ns()}"
    (scratch / "tmp").mkdir(parents=True)
    cpus = cpu_budget(args.budget)
    dump(root / "environment.json", {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version, "cpu_budget": cpus, "affinity_at_start": sorted(os.sched_getaffinity(0)),
        "environment": ENV_LIMITS, "lscpu": command_output(["lscpu"]),
        "memory": Path("/proc/meminfo").read_text(),
        "filesystem": command_output(["findmnt", "-T", str(scratch), "-n", "-o", "FSTYPE,OPTIONS"]),
        "ffmpeg": command_output([ffmpeg(), "-version"]), "perf": command_output(["perf", "--version"]),
        "perf_event_paranoid": Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
    })
    manifests = {}
    for scenario in args.scenarios:
        prepare(work_root(), scenario)
        source = work_root() / "inputs" / scenario / "manifest.json"
        manifests[scenario] = (source, json.loads(source.read_text(encoding="utf-8")))
        shutil.copy2(source, root / f"input-{scenario}.json")

    if args.workers:
        workers = args.workers
    else:
        if "main" not in manifests:
            raise ValueError("Auto-tuning requires the main scenario")
        warm_inputs(manifests["main"][1])
        candidates = [value for value in (1, 2, 4, 8) if value <= args.budget]
        rng = random.Random(args.seed - 1)
        times = {value: [] for value in candidates}
        for block in range(1, args.pilot_reps + 1):
            ordered = rng.sample(candidates, len(candidates))
            for workers in ordered:
                label = f"pilot-r{block}-p{workers}"
                trial, row = run_trial(args, scratch, root / "pilot" / label, cpus, "main", "base",
                                       workers, label)
                times[workers].append(row["end_to_end_s"])
                shutil.rmtree(trial)
        workers = min(times, key=lambda n: statistics.median(times[n]))
        dump(root / "pilot-selection.json", {"seconds": times, "selected_workers": workers})
    dump(root / "design.json", {
        "seed": args.seed, "repeats": args.repeats, "cpu_budget": cpus, "workers": workers,
        "scenarios": args.scenarios, "variants": args.variants, "warmup": "one baseline per scenario",
    })
    samples = []
    candidates = {}
    randomizer = random.Random(args.seed)
    for scenario, (manifest_path, manifest) in manifests.items():
        warm_inputs(manifest)
        label = f"{scenario}-warmup"
        trial, _ = run_trial(args, scratch, root / "warmup" / label, cpus, scenario, "base", workers, label)
        shutil.rmtree(trial)
        for block in range(1, args.repeats + 1):
            for slot, variant in enumerate(randomizer.sample(args.variants, len(args.variants)), 1):
                label = f"{scenario}-r{block:02d}-s{slot:02d}-{variant}"
                trial, row = run_trial(args, scratch, root / "raw" / label, cpus, scenario, variant,
                                       workers, label)
                row.update(block=block, slot=slot)
                samples.append(row)
                dump(root / "observations.json", samples)
                if block == 1:
                    candidates[scenario, variant] = (manifest_path, trial)
                else:
                    shutil.rmtree(trial)

    correctness = []
    for scenario in args.scenarios:
        reference = validate(*candidates[scenario, "base"])
        for variant in args.variants:
            manifest, trial = candidates[scenario, variant]
            fingerprints = reference if variant == "base" else validate(manifest, trial)
            if fingerprints != reference:
                raise RuntimeError(f"Decoded frame/timestamp mismatch: {scenario}/{variant}")
            correctness.append({"scenario": scenario, "variant": variant, "status": "passed",
                                "clips": fingerprints})
        dump(root / "correctness.json", correctness)
    dump(root / "formal.json", prove_padding())
    for _, trial in candidates.values():
        shutil.rmtree(trial)
    if args.profile and "main" in manifests:
        dump(root / "profiling-status.json", {
            name: profile(args, scratch, root, cpus, workers, name)
            for name in ("base", "ABC")
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pilot-reps", type=int, default=2)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1249)
    parser.add_argument("--scenarios", nargs="+", choices=tuple(SCENARIOS), default=["main", "short", "large"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--profile", action="store_true")
    arguments = parser.parse_args()
    if "base" not in arguments.variants or len(set(arguments.variants)) != len(arguments.variants):
        parser.error("--variants requires a baseline and distinct variant names")
    if arguments.repeats < 1 or arguments.budget < 1 or arguments.pilot_reps < 1:
        parser.error("repeat counts and CPU budget must be positive")
    run(arguments)
