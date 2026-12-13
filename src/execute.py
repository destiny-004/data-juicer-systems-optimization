"""Data-Juicer video normalization with independently switchable execution policies."""

import argparse
import json
import os
import resource
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import datasets
from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.base_op import OPERATORS, Mapper

from codec import HEIGHT, WIDTH, ffmpeg_argv, invoke_ffmpeg, through_libav
from pipeline import append_json, difference
from policy import CoreLeasePool, Predicate, ffmpeg_thread_shape, legal_order
from plan import assign
from workload import dump, ffmpeg, sha256

SCHEDULES = ("static", "lpt", "fifo", "dynamic")
BACKENDS = ("cli", "libav", "avx2")
RESOURCES = ("fixed", "adaptive", "lease")


@dataclass(frozen=True)
class Settings:
    output: Path
    binary: str
    cpus: tuple
    workers: int
    threads: tuple
    resources: str
    schedule: str
    backend: str
    scaler: str
    native_library: Path | None
    native_filter: bool


def get_usage():
    return resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)


def normalize_job(job):
    asset = job["asset"]
    previous = get_usage()
    ready = time.monotonic()
    threads, request_cores = ffmpeg_thread_shape(asset, _SETTINGS.threads, _SETTINGS.resources != "fixed")
    if _LEASES:
        lease = _LEASES.acquire(request_cores)
    else:
        lease = nullcontext((_SETTINGS.cpus, 0.0))
    visible = _SETTINGS.output / "media" / f"{job['id']}.mp4"
    pending = visible.with_suffix(".part.mp4")
    profile = None
    wait4_usage = None
    path = _SETTINGS.backend
    with lease as (granted, blocked):
        start = time.monotonic()
        matches_shape = (
            asset["width"] == 1280 and asset["height"] == 720
            and asset["pixel_format"] == "yuv420p" and asset["color_range"] in (0, 1)
            and asset["sar"] == "1"
        )
        native_filter = _SETTINGS.native_filter and matches_shape
        if path == "cli":
            command = ffmpeg_argv(_SETTINGS.binary, asset["path"], pending, threads, _SETTINGS.scaler)
            if native_filter:
                command[command.index("-vf") + 1] = "djbox,setsar=1"
            wait4_usage = _FFMPEG_RUNNER(command)
        else:
            eligible = _NATIVE is not None and matches_shape
            profile = through_libav(asset["path"], pending, threads, _SETTINGS.scaler,
                                    native_kernel=_NATIVE if eligible else None)
            command = None
            path = "avx2" if eligible else "libav"
        pending.replace(visible)
        end = time.monotonic()
    following = get_usage()
    event = {
        "id": job["id"], "asset_key": job["asset_key"], "backend": path, "command": command,
        "estimated_cost": job["cost"], "pid": os.getpid(), "source_bytes": asset["bytes"],
        "frames": asset["frames"], "w": asset["width"], "h": asset["height"], "shard": job.get("shard"),
        "threads": threads, "cpus": granted, "ready": ready, "start": start, "end": end, "lease_wait_s": blocked,
        "bytes": visible.stat().st_size, "stages": profile, "native_filter": native_filter,
        "self_usage": difference(previous[0], following[0]),
        "child_usage": difference(previous[1], following[1]),
    }
    if wait4_usage is not None:
        event["wait4_usage"] = wait4_usage
    append_json(_SETTINGS.output / "jobs.jsonl", event)
    return {"id": job["id"], "path": str(visible)}


def bounded_dynamic(jobs, settings):
    """Keep at most two tasks per worker submitted and collect whichever completes first."""
    sequence = jobs
    if settings.schedule == "dynamic":
        sequence = sorted(jobs, key=lambda job: (-job["cost"], job["id"]))
    queue = iter(sequence)
    limit = min(len(jobs), 2 * settings.workers)
    completed = []
    with ProcessPoolExecutor(max_workers=settings.workers, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(normalize_job, next(queue)) for _ in range(limit)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            completed.extend(future.result() for future in done)
            for _ in done:
                job = next(queue, None)
                if job is None:
                    break
                pending.add(pool.submit(normalize_job, job))
    return completed


@OPERATORS.register_module("lossless_video_normalize_mapper")
class NormalizeVideoMapper(Mapper):
    def __init__(self, settings, dispatcher=None, **kwargs):
        super().__init__(num_proc=settings.workers, skip_op_error=False, **kwargs)
        self.settings = settings
        self.dispatcher = dispatcher

    def process_single(self, sample):
        return normalize_job(sample)

    def run(self, dataset, *, exporter=None, tracer=None):
        if self.dispatcher is not None:
            return NestedDataset.from_list(self.dispatcher(list(dataset), normalize_job))
        if self.settings.schedule in ("fifo", "dynamic"):
            return NestedDataset.from_list(bounded_dynamic(list(dataset), self.settings))
        return super().run(dataset, exporter=exporter, tracer=tracer)


def plan_jobs(rows, assets, reuse):
    jobs, index, joins = [], {}, []
    verified_digests = {}
    for row in rows:
        asset_key, = row["videos"]
        asset = assets[asset_key]
        if reuse and asset_key not in verified_digests:
            actual = sha256(Path(asset["path"]))
            if actual != asset["sha256"]:
                raise ValueError(f"Source bytes changed for {asset_key}")
            verified_digests[asset_key] = actual
        digest = verified_digests.get(asset_key)
        if reuse and digest in index:
            joins.append(index[digest])
            continue
        job_id = f"job-{len(jobs):05d}"
        cost = asset["frames"] * (asset["width"] * asset["height"] + WIDTH * HEIGHT) + 64 * asset["bytes"]
        jobs.append({"id": job_id, "asset_key": asset_key, "asset": asset, "cost": cost})
        if reuse:
            index[digest] = job_id
        joins.append(job_id)
    return jobs, joins


def run(args, *, dispatcher=None, filter_probe=None, source_selector=None, ffmpeg_runner=invoke_ffmpeg):
    global _SETTINGS, _LEASES, _NATIVE, _FFMPEG_RUNNER
    cpus = tuple(args.cpus)
    if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Specify distinct available Linux CPUs")
    if not 1 <= args.workers <= len(cpus):
        raise ValueError("Worker count must fit the CPU budget")
    if args.backend == "avx2" and (args.scaler != "area" or args.native_library is None):
        raise ValueError("The AVX2 path requires the area recipe and a built native library")
    native_filter = getattr(args, "native_filter", False)
    if native_filter and (args.backend != "cli" or args.scaler != "area"):
        raise ValueError("The native CLI filter requires the area recipe and a matching FFmpeg build")
    os.sched_setaffinity(0, cpus)
    args.output.mkdir(parents=True)
    (args.output / "media").mkdir()
    datasets.disable_caching()
    datasets.disable_progress_bars()
    _SETTINGS = Settings(
        args.output, ffmpeg(), cpus, args.workers, tuple(args.threads), args.resources,
        args.schedule, args.backend, args.scaler, args.native_library, native_filter,
    )
    _LEASES = CoreLeasePool(cpus) if args.resources == "lease" else None
    _FFMPEG_RUNNER = ffmpeg_runner
    _NATIVE = None
    if args.backend == "avx2":
        from native import load_kernel

        _NATIVE, implementation = load_kernel(args.native_library)
    else:
        implementation = args.backend
    before = get_usage()
    clock = time.monotonic()
    manifest = json.loads(args.input.read_text(encoding="utf-8"))
    assets = manifest["assets"]
    integrity_start = time.monotonic()
    if getattr(args, "verify_inputs", False):
        for key, asset in assets.items():
            if sha256(Path(asset["path"])) != asset["sha256"]:
                raise ValueError(f"Media bytes differ from the prepared manifest: {key}")
    integrity_s = time.monotonic() - integrity_start
    rows = [dict(row, source_frames=assets[row["videos"][0]]["frames"]) for row in manifest["rows"]]
    input_count = len(rows)
    predicate = None if args.predicate is None else Predicate(*args.predicate[:2], int(args.predicate[2]))
    order = legal_order(predicate, args.pushdown, all(asset.get("prepared_valid") is True for asset in assets.values()),
                        expose_intermediate=getattr(args, "expose_intermediate", False))
    filter_s = 0.0

    def matches(row, asset_key):
        nonlocal filter_s
        start = time.monotonic()
        if filter_probe is not None:
            filter_probe(assets[asset_key])
        keep = predicate.matches(row)
        filter_s += time.monotonic() - start
        return keep

    if order == "before":
        if source_selector is None:
            rows = [row for row in rows if matches(row, row["videos"][0])]
        else:
            selector_start = time.monotonic()
            rows = source_selector(rows, predicate)
            filter_s = time.monotonic() - selector_start
    parsed = time.monotonic()
    jobs, joins = plan_jobs(rows, assets, args.reuse)
    if jobs and args.schedule in ("static", "lpt"):
        jobs = assign(jobs, args.workers, args.schedule == "lpt")
    dataset = NestedDataset.from_list(jobs)
    planned = time.monotonic()
    if jobs:
        mapper = NormalizeVideoMapper(_SETTINGS, dispatcher=dispatcher, video_key="videos")
        processed = {row["id"]: row["path"] for row in
                     dataset.process([mapper], open_monitor=getattr(args, "dj_monitor", True))}
    else:
        processed = {}
        (args.output / "jobs.jsonl").touch()
    converted = time.monotonic()
    if set(processed) != {job["id"] for job in jobs}:
        raise RuntimeError("Media execution did not produce every planned job exactly once")
    kept = 0
    with (args.output / "output.jsonl").open("w", encoding="utf-8") as sink:
        for row, job_id in zip(rows, joins):
            output = dict(row, videos=[processed[job_id]], output_width=WIDTH, output_height=HEIGHT)
            if order == "after" and not matches(output, row["videos"][0]):
                continue
            kept += 1
            sink.write(json.dumps(output, ensure_ascii=False) + "\n")
    end = time.monotonic()
    after = get_usage()
    dump(args.output / "run.json", {
        "case": manifest["case"], "samples_in": input_count, "samples_out": kept, "jobs": len(jobs),
        "schedule": args.schedule, "resources": args.resources, "threads": list(args.threads),
        "backend": args.backend, "scaler": args.scaler, "filter_order": order, "reuse": args.reuse,
        "workers": args.workers, "cpus": cpus, "implementation": implementation,
        "start": clock, "mapping_start": planned, "mapping_end": converted, "end": end,
        "seconds": end - clock, "filter_s": filter_s, "integrity_s": integrity_s,
        "verify_inputs": getattr(args, "verify_inputs", False),
        "dj_monitor": getattr(args, "dj_monitor", True),
        "phases": {"metadata": parsed - clock, "planning": planned - parsed,
                                          "mapping": converted - planned, "join_export": end - converted},
        "self_usage": difference(before[0], after[0]), "child_usage": difference(before[1], after[1]),
    })


def parser():
    cmd = argparse.ArgumentParser()
    cmd.add_argument("--input", required=True, type=Path)
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--cpus", nargs="+", type=int, required=True)
    cmd.add_argument("--workers", type=int, required=True)
    cmd.add_argument("--threads", nargs=3, type=int, default=[1, 1, 1], metavar=("DECODE", "FILTER", "ENCODE"))
    cmd.add_argument("--schedule", choices=SCHEDULES, default="static")
    cmd.add_argument("--resources", choices=RESOURCES, default="fixed")
    cmd.add_argument("--backend", choices=BACKENDS, default="cli")
    cmd.add_argument("--scaler", choices=("bicubic", "area"), default="bicubic")
    cmd.add_argument("--predicate", nargs=3)
    cmd.add_argument("--pushdown", action="store_true")
    cmd.add_argument("--expose-intermediate", action="store_true",
                     help="Keep media for rows discarded by the filter; force filtering after mapping.")
    cmd.add_argument("--verify-inputs", action="store_true",
                     help="Check all source SHA-256 values within the measured batch before filtering.")
    cmd.add_argument("--reuse", action="store_true")
    cmd.add_argument("--native-library", type=Path)
    return cmd


_SETTINGS = _LEASES = _NATIVE = None
if __name__ == "__main__":
    run(parser().parse_args())
