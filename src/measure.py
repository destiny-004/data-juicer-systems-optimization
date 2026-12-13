"""Run paired experiments on a single Data-Juicer video recipe."""

import argparse
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from itertools import product
from multiprocessing import get_context
from pathlib import Path

# The study module fixes BLAS, accelerator visibility and offline loading before importing Data-Juicer.
from mechanisms import ENV, namespace, summarize_run

from checks import formal_checks, validate
from dispatch import PipeDispatcher, with_wait4
from execute import run
from experiment import command_output, cpu_budget
from policy import Predicate
from prepare import ROOT, build_isolated as build, write_manifest
from workload import dump, ffmpeg

TUNED = (4, (2, 1, 2))
JOINT = (6, (1, 1, 2))
AUTO = (8, (0, 0, 0))
FILTERS = {"W2": ("source_frames", "le", 48), "W5": ("annotation_instances", "ge", 12)}


@dataclass(frozen=True)
class Variant:
    name: str
    schedule: str
    slots: tuple = TUNED
    early: bool = False
    cost: str = "metadata"
    backend: str = "cli"
    scaler: str = "bicubic"
    native_library: Path | None = None
    native_filter: bool = False


def factorial():
    for early, joint, queue in product((False, True), repeat=3):
        tag = "".join(letter for letter, bit in zip("FTQ", (early, joint, queue)) if bit) or "base"
        yield Variant(tag, "pipe-fifo" if queue else "pipe-contiguous", JOINT if joint else TUNED, early)


def priority_cases():
    controls = [Variant("hf-static", "static"), Variant("hf-auto", "static", AUTO)]
    comparisons = [Variant("hf-lpt", "lpt"), Variant("pipe-lpt", "pipe-lpt"),
                   Variant("pipe-cost", "pipe-cost"), Variant("prior-queue", "dynamic")]
    variants = list(factorial())
    return {"W2": variants + controls + comparisons, "W5": variants + controls}


def audit_manifest():
    parent = load(build("W2-half", 1))
    rows = [row for row in parent["rows"] if int(row["id"].split("-")[-1]) < 16]
    assets = {row["videos"][0]: parent["assets"][row["videos"][0]] for row in rows}
    return write_manifest("W2-audit", assets, rows, parent["source"])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def child(args, case, log, *, audit=False, probe=None):
    with log.open("w", encoding="utf-8") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        dispatcher = None
        if case.schedule.startswith("pipe-"):
            dispatcher = PipeDispatcher(case.schedule.removeprefix("pipe-"), args.workers, args.output / "timeline.json")
        kwargs = {"dispatcher": dispatcher, "filter_probe": probe}
        if audit:
            kwargs["ffmpeg_runner"] = with_wait4
        run(args, **kwargs)


def trial(folder, scratch, manifest, cpus, variant, label, predicate, *, audit=False, probe=None, watch=None, monitor=True):
    folder.mkdir(parents=True)
    workers, threads = variant.slots
    opts = namespace(manifest, scratch / label, cpus, workers, threads, variant.native_library,
                     schedule="static" if variant.schedule.startswith("pipe-") else variant.schedule,
                     backend=variant.backend, scaler=variant.scaler, predicate=predicate, pushdown=variant.early,
                     native_filter=variant.native_filter)
    opts.dj_monitor = monitor
    dump(folder / "settings.json", {"variant": dict(asdict(variant), native_library=str(variant.native_library)),
                                   "manifest": str(manifest), "cpus": cpus, "predicate": predicate, "wait4_audit": audit})
    start = time.monotonic()
    process = get_context("fork").Process(target=child, args=(opts, variant, folder / "pipeline.log"),
                                          kwargs={"audit": audit, "probe": probe})
    process.start()
    if watch:
        dump(folder / "rss-samples.json", watch(process))
    process.join()
    lifecycle = time.monotonic() - start
    if process.exitcode != 0:
        log = (folder / "pipeline.log").read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"{label} exited with status {process.exitcode}\n" + "\n".join(log.splitlines()[-30:]))
    observation = summarize_run(opts.output, label)
    observation.update(variant=variant.name, actual_schedule=variant.schedule, child_wall_s=lifecycle, cost=variant.cost)
    for name in ("run.json", "jobs.jsonl", "output.jsonl", "timeline.json"):
        source = opts.output / name
        if source.is_file():
            shutil.copy2(source, folder / name)
    print(f"{label:31s} {observation['seconds']:7.3f} s   {observation['jobs']:3d} jobs   "
          f"{observation['cpu_s']:6.2f} CPU-s", flush=True)
    return observation, opts.output


def verify_trials(manifest, representatives):
    baseline = None
    checks = []
    for name, path, rule in representatives:
        expected = Predicate(*rule) if rule else None
        if baseline and baseline[0] != rule:
            baseline = None
        signatures, media = validate(manifest, path / "output.jsonl", expected)
        if baseline is not None and signatures != baseline[1]:
            raise RuntimeError(f"{name} changed output pixels, timestamps or selected samples")
        baseline = (rule, signatures)
        checks.append({"variant": name, "rows": len(signatures), "files": media, "signatures": signatures, "passed": True})
        shutil.rmtree(path)
    return checks


def measure_groups(folder, manifest, scratch, cpus, variants, repeats, seed, rule, *, warmup=True, probe_for=None, watch=None):
    folder.mkdir(parents=True)
    shutil.copy2(manifest, folder / "input.json")
    rng = random.Random(seed)
    if warmup:
        _, output = trial(folder / "warmup", scratch, manifest, cpus, variants[0], "warmup", rule)
        shutil.rmtree(output)
    results, representatives = [], []
    for block in range(1, repeats + 1):
        for position, variant in enumerate(rng.sample(variants, len(variants)), 1):
            label = f"r{block:02d}-s{position:02d}-{variant.name}"
            probe = probe_for(variant.cost) if probe_for else None
            row, output = trial(folder / "raw" / label, scratch, manifest, cpus, variant, label, rule,
                                probe=probe, watch=watch)
            row.update(block=block, position=position)
            results.append(row)
            if block == 1:
                representatives.append((variant.name, output, rule))
            else:
                shutil.rmtree(output)
            dump(folder / "observations.json", results)
    dump(folder / "correctness.json", verify_trials(manifest, representatives))
    return results


def check_usage(folder, scratch, cpus):
    folder.mkdir(parents=True)
    manifest = audit_manifest()
    shutil.copy2(manifest, folder / "input.json")
    for variant in (Variant("audit-static", "pipe-contiguous"), Variant("audit-fifo", "pipe-fifo", JOINT),
                    Variant("audit-hf", "static")):
        _, output = trial(folder / variant.name, scratch, manifest, cpus, variant, variant.name, None, audit=True)
        shutil.rmtree(output)


def host_and_scratch(evidence, label):
    scratch = ROOT / "runs" / f"final-{label}-{time.time_ns()}"
    scratch.mkdir(parents=True)
    dump(evidence / "environment.json", {
        "affinity": sorted(os.sched_getaffinity(0)), "lscpu": command_output(["lscpu"]),
        "ffmpeg": command_output([ffmpeg(), "-version"]), "uname": command_output(["uname", "-a"]),
        "environment": ENV, "filesystem": command_output(["findmnt", "-n", "-T", str(scratch), "-o", "FSTYPE"]),
    })
    return scratch


def priority(options):
    evidence = options.evidence.resolve()
    evidence.mkdir(parents=True)
    scratch = host_and_scratch(evidence, "priority")
    cpus = cpu_budget(8)
    if len(cpus) != 8:
        raise ValueError("The primary experiment requires eight distinct guest CPU cores")
    selected = priority_cases()
    dump(evidence / "design.json", {"cases": options.cases, "cpus": cpus, "repeats": options.repeats,
                                    "seed": options.seed, "factors": {"F": "filter before", "T": JOINT, "Q": "shared FIFO"},
                                    "baseline": [TUNED, "pipe-contiguous", "filter after", "one bicubic FFmpeg invocation"],
                                    "modes": {name: [asdict(v) for v in selected[name]] for name in options.cases}})
    for offset, case in enumerate(options.cases):
        measure_groups(evidence / case, build(case, 6), scratch, cpus, selected[case], options.repeats, options.seed + offset,
                       FILTERS[case])
    check_usage(evidence / "usage-audit", scratch, cpus)
    dump(evidence / "formal.json", formal_checks())
    shutil.rmtree(scratch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1228)
    parser.add_argument("--cases", nargs="+", choices=tuple(FILTERS), default=list(FILTERS))
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("Specify a positive repeat count and unique cases")
    priority(args)
