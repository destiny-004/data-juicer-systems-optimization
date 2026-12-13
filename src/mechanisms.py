"""Measure, inspect and validate the expanded Data-Juicer study."""

import argparse
import gzip
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

ENV = {
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
}
os.environ.update(ENV)

import av
import psutil

from checks import formal_checks, validate
from codec import through_libav
from execute import run
from experiment import command_output, cpu_budget
from native import build_kernel, load_kernel
from policy import Predicate
from prepare import CASES, ROOT
from verify import read_jsonl
from workload import dump, ffmpeg, sha256

HERE = Path(__file__).resolve().parent
PILOT = {
    "p2-auto": (2, (0, 0, 0)), "p4-auto": (4, (0, 0, 0)), "p8-auto": (8, (0, 0, 0)),
    "p2-414": (2, (4, 1, 4)), "p4-212": (4, (2, 1, 2)), "p4-111": (4, (1, 1, 1)),
    "p8-111": (8, (1, 1, 1)), "p8-211": (8, (2, 1, 1)), "p4-221": (4, (2, 2, 1)),
}
DESIGNS = {
    "W1": ("base", "dynamic", "cli-area", "libav-area", "avx2-area"),
    "W2": ("auto-threads", "base", "lpt", "fifo", "dynamic", "adaptive", "lease",
           "dynamic-lease", "filter-after", "filter-before"),
    "W2-shuffled": ("base", "lpt", "dynamic"),
    "W2-half": ("base", "dynamic"),
    "W3": ("base", "reuse"),
    "W4": ("auto-threads", "base", "dynamic", "adaptive", "lease"),
    "W5": ("base", "dynamic", "lease", "filter-after", "filter-before", "filter-plus-queue"),
}


def namespace(path, out, cpus, workers, threads, library, **kwargs):
    values = dict(output=out, input=path, cpus=cpus, workers=workers, threads=threads,
                  resources="fixed", schedule="static", backend="cli", scaler="bicubic",
                  predicate=None, pushdown=False, reuse=False, native_library=library)
    values.update(kwargs)
    return SimpleNamespace(**values)


def execute_child(args, log):
    with log.open("w", encoding="utf-8") as output:
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
        run(args)


def trial(folder, args, label):
    folder.mkdir(parents=True)
    dump(folder / "settings.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    start = time.monotonic()
    child = get_context("fork").Process(target=execute_child, args=(args, folder / "pipeline.log"))
    child.start()
    child.join()
    cold = time.monotonic() - start
    if child.exitcode:
        content = (folder / "pipeline.log").read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"{label}:\n" + "\n".join(content.splitlines()[-30:]))
    observation = summarize_run(args.output, label)
    for name in ("run.json", "jobs.jsonl", "output.jsonl"):
        shutil.copy2(args.output / name, folder / name)
    observation["child_wall_s"] = cold
    dump(folder / "observation.json", observation)
    print(f"{label:27s} {observation['seconds']:7.3f} s   "
          f"{observation['jobs']:3d} jobs   {observation['cpu_s']:6.2f} CPU-s", flush=True)
    return observation


def summarize_run(folder, label):
    row = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    events = read_jsonl(folder / "jobs.jsonl")
    if len(events) != row["jobs"] or len({event["id"] for event in events}) != row["jobs"]:
        raise RuntimeError(f"Each media job should appear once in {label}")
    totals = defaultdict(float)
    worker_ends = {}
    stage = defaultdict(float)
    for event in events:
        pid = event["pid"]
        totals[pid] += event["end"] - event["start"]
        worker_ends[pid] = max(event["end"], worker_ends.get(pid, 0))
        for part, duration in (event["stages"] or {}).items():
            stage[part] += duration
    # Empirical per-process totals count all of its job intervals, excluding time queued for a lease.
    cpu_s = sum(row[name]["utime"] + row[name]["stime"] for name in ("self_usage", "child_usage"))
    row.update(
        label=label, cpu_s=cpu_s, avg_cpu_fraction=cpu_s / row["seconds"] / len(row["cpus"]),
        longest_worker_s=max(totals.values(), default=0.0),
        worker_s=dict(totals), worker_ends=worker_ends,
        drain_tail_s=max(worker_ends.values(), default=0.0) - min(worker_ends.values(), default=0.0),
        lease_wait_s=sum(e["lease_wait_s"] for e in events),
        bytes_written=sum(e["bytes"] for e in events), cli_calls=sum(e["backend"] == "cli" for e in events),
        voluntarily_switched=sum(e[k]["nvcsw"] for e in events for k in ("self_usage", "child_usage")),
        involuntarily_switched=sum(e[k]["nivcsw"] for e in events for k in ("self_usage", "child_usage")),
        video_stages_s=dict(stage),
    )
    return row


def profile_thread_counts(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        children = []
    threads = Counter()
    for child in children:
        proc_tasks = Path(f"/proc/{child.pid}/task")
        try:
            tasks = list(proc_tasks.iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                state = (task / "stat").read_text().rsplit(")", 1)[1].split()[0]
            except (OSError, IndexError):
                continue
            threads[state] += 1
    return {"processes": len(children), "running_or_runnable": threads["R"], "thread_states": threads}


def collect_diagnosis(folder, scratch, case, cpus, library):
    folder.mkdir(parents=True)
    baseline = namespace(case, scratch / "profile-dj", cpus, 4, (2, 1, 2), library)
    if shutil.which("perf"):
        data = scratch / "baseline-perf.data"
        events = "task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,cache-misses"
        command = [
            "taskset", "-c", ",".join(map(str, cpus)), "perf", "record", "-q", "-F", "97",
            "-e", "cpu-clock:u", "--call-graph", "dwarf,4096", "-o", str(data), "--",
            "perf", "stat", "-x", ";", "-o", str(folder / "perf-stat.csv"), "-e", events, "--",
            sys.executable, str(HERE / "execute.py"), "--input", str(case), "--output", str(baseline.output),
            "--cpus", *map(str, cpus), "--workers", "4", "--threads", "2", "1", "2",
        ]
        dump(folder / "perf-command.json", command)
        snapshots = []
        with (folder / "pipeline.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                snapshots.append(dict(time=time.monotonic(), **profile_thread_counts(process)))
                time.sleep(0.10)
        dump(folder / "thread-samples.json", snapshots)
        if not process.returncode:
            with gzip.open(folder / "perf-stacks.txt.gz", "wb") as stack_output:
                sample = subprocess.Popen(["perf", "script", "-i", str(data)], stdout=subprocess.PIPE)
                with sample.stdout:
                    shutil.copyfileobj(sample.stdout, stack_output)
                sample.wait()
            flat = command_output(["perf", "report", "--stdio", "-i", str(data), "--no-children",
                                   "--percent-limit", "0.5", "--sort", "comm,dso,symbol"])
            (folder / "perf-report.txt").write_text(flat["output"], encoding="utf-8")
            for name in ("jobs.jsonl", "run.json"):
                shutil.copy2(baseline.output / name, folder / name)
            dump(folder / "observation.json", summarize_run(baseline.output, "profile-baseline"))
            shutil.rmtree(baseline.output)
    manifest = json.loads(case.read_text(encoding="utf-8"))
    cohorts = defaultdict(list)
    for key, asset in manifest["assets"].items():
        cohorts[asset["cohort"]].append((key, asset))
    components = []
    saved_affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {cpus[0]})
        for group in cohorts.values():
            for key, asset in group[::max(1, len(group) // 4)][:4]:
                target = scratch / f"serial-{key}.mp4"
                block = through_libav(asset["path"], target, (1, 1, 1), "bicubic")
                components.append({"id": key, "width": asset["width"], "height": asset["height"],
                                   "frames": asset["frames"], "stages": block})
                target.unlink()
    finally:
        os.sched_setaffinity(0, saved_affinity)
    dump(folder / "serial-stages.json", components)


def calibrate(root, scratch, cpus, inputs, library, rng, repeats):
    folder = root / "pilot"
    observations = []
    names = [key for key in PILOT if PILOT[key][0] <= len(cpus)]
    for block in range(1, repeats + 1):
        for key in rng.sample(names, len(names)):
            p, th = PILOT[key]
            label = f"pilot-{block:02d}-{key}"
            opts = namespace(inputs, scratch / label, cpus, p, th, library)
            row = trial(folder / label, opts, label)
            row.update(block=block, config=key)
            observations.append(row)
            shutil.rmtree(opts.output)
    times = {key: statistics.median(r["seconds"] for r in observations if r["config"] == key) for key in names}
    auto = min((key for key in times if key.endswith("auto")), key=times.get)
    tuned = min((key for key in times if not key.endswith("auto")), key=times.get)
    result = {"auto": auto, "tuned": tuned, "seconds": times, "samples": observations}
    dump(root / "tuning.json", result)
    return result


def options_for(case, variant, tuned, auto):
    changes = {}
    if variant == "auto-threads":
        workers, threads = auto
    else:
        workers, threads = tuned
    if variant in ("lpt", "fifo", "dynamic"):
        changes["schedule"] = variant
    if variant in ("lease", "adaptive"):
        changes["resources"] = variant
    if variant == "dynamic-lease":
        changes.update(schedule="dynamic", resources="lease")
    if variant == "reuse":
        changes["reuse"] = True
    if variant.startswith("filter-"):
        changes["predicate"] = ("annotation_instances", "ge", 12) if case == "W5" else ("source_frames", "le", 48)
        changes["pushdown"] = variant != "filter-after"
        if variant == "filter-plus-queue":
            changes["schedule"] = "dynamic"
    if variant.endswith("-area"):
        changes.update(backend=variant.split("-")[0], scaler="area")
    return workers, threads, changes


def run_study(config):
    root = config.evidence.resolve()
    root.mkdir(parents=True, exist_ok=config.continue_run)
    if config.continue_run and any((root / name).exists() for name in ("design.json", "warmup", "raw")):
        raise ValueError("Use a fresh evidence directory after timed runs have started")
    scratch = ROOT / "runs" / f"{root.name}-{time.time_ns()}"
    scratch.mkdir(parents=True)
    cpus = cpu_budget(config.budget)
    library = ROOT / "build" / "box2.so"
    build_command = build_kernel(library)
    _, variant = load_kernel(library)
    dump(root / "environment.json", {
        "python": sys.version, "libav": av.library_versions, "pyav": av.__version__,
        "ffmpeg": command_output([ffmpeg(), "-version"]), "lscpu": command_output(["lscpu"]),
        "linux": command_output(["uname", "-a"]), "cpus": cpus, "compile_command": build_command,
        "memory": Path("/proc/meminfo").read_text(encoding="utf-8"),
        "native_implementation": variant, "native_library_sha256": sha256(library),
        "native_assembly": [line.strip() for line in command_output(["objdump", "-d", str(library)])["output"].splitlines()
                            if "vpmaddubsw" in line or "vpsrlw" in line],
        "perf_event_paranoid": Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
        "filesystem": command_output(["findmnt", "-T", str(scratch), "-n", "-o", "FSTYPE"]),
        "environment": ENV,
    })
    from prepare import build_isolated as prepare_case

    for case in config.cases:
        shutil.copy2(prepare_case(case, config.prepare_workers), root / f"input-{case}.json")
    if config.profile and not (root / "diagnosis").exists():
        collect_diagnosis(root / "diagnosis", scratch, prepare_case("W2", config.prepare_workers), cpus, library)
    rng = random.Random(config.seed)
    if config.continue_run and (root / "tuning.json").exists():
        tuning = json.loads((root / "tuning.json").read_text(encoding="utf-8"))
    else:
        tuning = calibrate(root, scratch, cpus, prepare_case("W2-half", config.prepare_workers), library,
                           rng, config.pilot_repeats)
    tuned, auto = PILOT[tuning["tuned"]], PILOT[tuning["auto"]]
    dump(root / "formal.json", formal_checks())
    if config.pilot_only:
        return
    observations = []
    checks = []
    variants_by_case = {case: DESIGNS[case] for case in config.cases}
    if config.quick:
        quick_variants = {"base", "dynamic", "reuse", "filter-before", "filter-after", "cli-area", "libav-area", "avx2-area"}
        variants_by_case = {case: tuple(v for v in variants if v in quick_variants)
                            for case, variants in variants_by_case.items()}
    dump(root / "design.json", {
        "seed": config.seed, "repeats": config.repeats, "cases": config.cases, "workers_and_threads": tuned,
        "auto_worker_configuration": auto, "cases_variants": variants_by_case,
        "quick": config.quick, "cpu_budget": config.budget,
        "launcher": "independent fork after common imports; cache warm; serial trial execution",
    })
    for case in config.cases:
        path = prepare_case(case, config.prepare_workers)
        label = f"{case}-warmup"
        warmup = namespace(path, scratch / label, cpus, *tuned, library)
        trial(root / "warmup" / label, warmup, label)
        shutil.rmtree(warmup.output)
        representative = {}
        for block in range(1, config.repeats + 1):
            variants = variants_by_case[case]
            for slot, variant_name in enumerate(rng.sample(variants, len(variants)), 1):
                label = f"{case}-r{block:02d}-s{slot:02d}-{variant_name}"
                p, th, changes = options_for(case, variant_name, tuned, auto)
                opts = namespace(path, scratch / label, cpus, p, th, library, **changes)
                result = trial(root / "raw" / label, opts, label)
                result.update(block=block, slot=slot, variant=variant_name)
                observations.append(result)
                dump(root / "observations.json", observations)
                if block == 1:
                    representative[variant_name] = opts
                else:
                    shutil.rmtree(opts.output)
        baselines = {}
        for v, opts in sorted(representative.items(), key=lambda kv: (
            kv[0] not in ("base", "filter-after", "libav-area"), kv[0]
        )):
            check = Predicate(*opts.predicate) if opts.predicate else None
            signature, outputs = validate(path, opts.output / "output.jsonl", check)
            group = "filter" if opts.predicate else opts.scaler
            if group in baselines and signature != baselines[group]:
                raise RuntimeError(f"Output changed in {case}/{v}")
            baselines.setdefault(group, signature)
            checks.append({"case": case, "variant": v, "rows": len(signature), "unique_outputs": outputs,
                           "frames": sum(item["frames"] for item in signature.values()), "signatures": signature,
                           "passed": True, "group": group})
            shutil.rmtree(opts.output)
        dump(root / "correctness.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pilot-repeats", type=int, default=2)
    parser.add_argument("--prepare-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1212)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--continue-run", action="store_true", help="reuse diagnosis and tuning from a pilot-only run")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.pilot_repeats < 1 or args.budget < 2:
        parser.error("Positive repeat counts and at least two CPU cores are required")
    run_study(args)
