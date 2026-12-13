"""Run independent worker trials and verify ordered rows and decoded media."""

import argparse
import functools
import hashlib
import inspect
import json
import multiprocessing
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ENV = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
os.environ.update(ENV)

import av
from data_juicer.ops.op_fusion import GeneralFusedOP, fuse_operators
from data_juicer.ops.mapper.video_ffmpeg_wrapped_mapper import VideoFFmpegWrappedMapper

from experiment import command_output, cpu_budget
from fusion_inputs import prepare_scenario
from fusion_pipeline import CONTROLS, VARIANTS, run
from verify import fingerprint, read_jsonl
from workload import dump, ffmpeg, work_root

CASE_VARIANTS = {
    "main": ("separate", "auto", "general", "default", "base"),
    "shared": VARIANTS,
    "mixed": ("base", "A", "B", "C", "AC", "ABC"),
    "shuffled": ("base", "C"),
    "micro": ("base", "B"),
}
HERE = Path(__file__).resolve().parent


def child_trial(args, log):
    with log.open("w", encoding="utf-8") as output:
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
        run(args)


def trial(root, scratch, args, files, cpus, workers, scenario, variant, label, perf=None):
    root.mkdir(parents=True)
    output = scratch / label
    config = SimpleNamespace(input=files[scenario], output=output, variant=variant, workers=workers,
                             cpus=",".join(map(str, cpus)))
    script_args = [sys.executable, str(HERE / "fusion_pipeline.py")]
    for key in ("input", "output", "variant", "workers", "cpus"):
        script_args += [f"--{key}", str(getattr(config, key))]
    proc_start = time.perf_counter()
    if args.fresh_python or perf:
        command = ["taskset", "-c", config.cpus, *(perf or []), *script_args]
        mode = "fresh interpreter"
        with (root / "pipeline.log").open("w", encoding="utf-8") as log:
            child = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        exit_code = child.returncode
    else:
        mode = "fork after imports"
        os.sched_setaffinity(0, cpus)
        process = multiprocessing.get_context("fork").Process(
            target=child_trial, args=(config, root / "pipeline.log"))
        process.start()
        process.join()
        exit_code = process.exitcode
    total = time.perf_counter() - proc_start
    dump(root / "invocation.json", {"argv_for_fresh_replay": script_args, "env": ENV, "launcher": mode,
                                   "perf": perf, "exit_code": exit_code})
    if exit_code:
        message = (root / "pipeline.log").read_text(encoding="utf-8", errors="replace").splitlines()
        if variant != "general":
            raise RuntimeError(f"{label}: {message[-12:]}")
        observation = {"label": label, "variant": variant, "scenario": scenario, "exit_code": exit_code,
                       "error": "\n".join(message[-12:])}
        dump(root / "observation.json", observation)
        print(f"{label} upstream general_fused_op exit {exit_code}", flush=True)
        return output, observation
    for name in ("run.json", "output.jsonl", "media.jsonl"):
        shutil.copy2(output / name, root / name)
    observation = json.loads((output / "run.json").read_text(encoding="utf-8"))
    events = read_jsonl(output / "media.jsonl")
    ffmpeg_calls = sum(e["backend"] != "libav" for e in events)
    if variant in VARIANTS and len(events) != observation["media_jobs"]:
        raise RuntimeError(f"Media job count mismatch for {label}")
    if variant == "auto" and not observation["control"]["same_operator_objects"]:
        raise RuntimeError("Unexpected auto fusion for this pair of mappers")
    if variant in ("auto", "separate") and len(events) != 2 * observation["media_jobs"]:
        raise RuntimeError(f"Stock media call count mismatch for {label}")
    loads = defaultdict(float)
    predicts = defaultdict(int)
    for event in events:
        loads[event["pid"]] += event["elapsed_s"]
    for job in observation["jobs_by_shard"]:
        predicts[job["shard"]] += job["cost"]
    observation.update(
        label=label, exit_code=exit_code, elapsed_process_s=total, backend_calls=len(events),
        ffmpeg_calls=ffmpeg_calls, written_bytes=sum(e["output_bytes"] for e in events),
        media_cpu_s=sum(e[k]["utime"] + e[k]["stime"]
                        for e in events for k in ("self_rusage", "child_rusage")),
        voluntary_switches=sum(e[k]["nvcsw"] for e in events for k in ("self_rusage", "child_rusage")),
        involuntary_switches=sum(e[k]["nivcsw"] for e in events for k in ("self_rusage", "child_rusage")),
        longest_worker_s=max(loads.values()), worker_busy_s=dict(loads), predicted_shard_cost=dict(predicts),
    )
    dump(root / "observation.json", observation)
    print(f"{label:28s} {observation['end_to_end_s']:.3f} s  "
          f"{observation['media_jobs']} media jobs  {ffmpeg_calls} CLI calls", flush=True)
    return output, observation


def validate(manifest_path, trial_output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = read_jsonl(trial_output / "output.jsonl")
    if len(output) != len(manifest["rows"]):
        raise ValueError("Sample count changed")
    decode_once = functools.lru_cache(maxsize=None)(fingerprint)
    checks = []
    for row, result in zip(manifest["rows"], output):
        if dict(result, videos=row["videos"]) != row or len(result["videos"]) != len(row["videos"]):
            raise ValueError(f"Sample identity, order or annotation changed for {row['id']}")
        decoded = [decode_once(path, manifest["assets"][asset]["frames"])
                   for asset, path in zip(row["videos"], result["videos"])]
        checks.append({"id": row["id"], "decodes": decoded})
    return checks, decode_once.cache_info().misses


def source_identities():
    records = {}
    for obj in (fuse_operators, GeneralFusedOP, VideoFFmpegWrappedMapper):
        filename = Path(inspect.getsourcefile(obj))
        records[obj.__name__] = {
            "path": str(filename), "sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
            "definition_line": inspect.getsourcelines(obj)[1],
        }
    return records


def benchmark(args):
    root = args.evidence.resolve()
    root.mkdir(parents=True, exist_ok=False)
    scratch = work_root() / "fusion-runs" / f"{root.name}-{time.time_ns()}"
    scratch.mkdir(parents=True)
    cpus = cpu_budget(args.budget)
    files = {scenario: prepare_scenario(scenario) for scenario in args.scenarios}
    dump(root / "environment.json", {
        "cpus": cpus, "lscpu": command_output(["lscpu"]), "linux": command_output(["uname", "-a"]),
        "python": sys.version, "ffmpeg": command_output([ffmpeg(), "-version"]),
        "pyav": av.__version__, "libav": av.library_versions,
        "upstream_definitions": source_identities(), "environment": ENV,
        "perf_event_paranoid": Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip(),
    })
    for case, manifest in files.items():
        shutil.copy2(manifest, root / f"input-{case}.json")
    randomizer = random.Random(args.seed)
    workers = args.workers
    if not workers:
        tuning_case = "mixed" if "mixed" in files else next(iter(files))
        values = [n for n in (1, 2, 4, 8) if n <= len(cpus)]
        tuning = defaultdict(list)
        for block in range(1, 3):
            for value in randomizer.sample(values, len(values)):
                label = f"pilot-r{block}-p{value}"
                trial_dir, row = trial(root / "pilot" / label, scratch, args, files, cpus, value,
                                       tuning_case, "base", label)
                tuning[value].append(row["end_to_end_s"])
                shutil.rmtree(trial_dir)
        workers = min(values, key=lambda value: statistics.median(tuning[value]))
        dump(root / "pilot.json", {"scenario": tuning_case, "selected_workers": workers, "seconds": tuning})

    manifest_rows, observations, saved = [], [], {}
    for scenario in files:
        schedule_workers = min(8, args.budget) if scenario == "micro" else workers
        variants = args.variants or CASE_VARIANTS[scenario]
        manifest_rows.append({"scenario": scenario, "variants": list(variants), "workers": schedule_workers})
        label = f"{scenario}-warmup"
        directory, _ = trial(root / "warmup" / label, scratch, args, files, cpus, schedule_workers,
                             scenario, "base", label)
        shutil.rmtree(directory)
        for block in range(1, args.repeats + 1):
            for slot, variant in enumerate(randomizer.sample(list(variants), len(variants)), 1):
                label = f"{scenario}-r{block:02d}-s{slot:02d}-{variant}"
                directory, row = trial(root / "raw" / label, scratch, args, files, cpus, schedule_workers,
                                       scenario, variant, label)
                row.update(block=block, slot=slot)
                observations.append(row)
                if block == 1:
                    saved[scenario, variant] = directory
                elif directory.exists():
                    shutil.rmtree(directory)
                dump(root / "observations.json", observations)
    dump(root / "design.json", {"budget": args.budget, "seed": args.seed, "repeat_count": args.repeats,
                               "fresh_python": args.fresh_python, "scenarios": manifest_rows})

    correctness = []
    for scenario in files:
        reference, _ = validate(files[scenario], saved[scenario, "base"])
        for variant in args.variants or CASE_VARIANTS[scenario]:
            directory = saved[scenario, variant]
            try:
                checks, decode_count = validate(files[scenario], directory)
                if checks != reference:
                    raise ValueError("Decoded pixels or timestamps differ from one-pass reference")
            except (AssertionError, ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
                if variant != "general":
                    raise
                correctness.append({"scenario": scenario, "variant": variant, "passed": False,
                                    "error": str(error)})
            else:
                correctness.append({"scenario": scenario, "variant": variant, "passed": True,
                                    "distinct_decoded_outputs": decode_count, "rows": checks})
            if directory.exists():
                shutil.rmtree(directory)
        dump(root / "correctness.json", correctness)
    if args.profile and "mixed" in files and shutil.which("perf"):
        for variant in ("base", "C"):
            folder = root / "profile" / variant
            stat = ["perf", "stat", "-x", ";", "-o", str(folder / "perf-stat.csv"),
                    "-e", "task-clock,page-faults,cycles,instructions,cache-misses", "--"]
            label = f"profile-{variant}"
            directory, _ = trial(folder, scratch, args, files, cpus, workers, "mixed", variant, label, stat)
            shutil.rmtree(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--scenarios", nargs="+", choices=tuple(CASE_VARIANTS), default=list(CASE_VARIANTS))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS + CONTROLS)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12249)
    parser.add_argument("--fresh-python", action="store_true")
    parser.add_argument("--profile", action="store_true")
    config = parser.parse_args()
    if config.variants and ("base" not in config.variants or len(set(config.variants)) != len(config.variants)):
        parser.error("Variants must be distinct and include base")
    if config.workers is not None and not 1 <= config.workers <= config.budget:
        parser.error("workers must be within CPU budget")
    if config.repeats < 1:
        parser.error("repeat count must be positive")
    benchmark(config)
