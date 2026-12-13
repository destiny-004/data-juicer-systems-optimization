"""Ablate three Data-Juicer video execution changes against a tuned one-pass recipe."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import datasets
import ffmpeg as graph
from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.base_op import OPERATORS, Mapper
from data_juicer.ops.mapper.video_ffmpeg_wrapped_mapper import VideoFFmpegWrappedMapper
from data_juicer.ops.op_fusion import GeneralFusedOP, fuse_operators

from fusion_media import PAD, SCALE, call_cli, cli_command, native_transcode
from pipeline import append_json, difference
from plan import assign, build_jobs, identity
from workload import dump, ffmpeg

VARIANTS = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
CONTROLS = ("separate", "auto", "general", "default")


def usage():
    return tuple(resource.getrusage(kind) for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))


def record_usage(before, args, start, source, target, backend, shard=None, job=None):
    after = usage()
    own, children = (difference(a, b) for a, b in zip(before, after))
    append_json(args.output / "media.jsonl", {
        "job": job, "shard": shard, "pid": os.getpid(), "backend": backend,
        "source": str(source), "target": str(target), "elapsed_s": time.perf_counter() - start,
        "output_bytes": target.stat().st_size, "self_rusage": own, "child_rusage": children,
    })


@OPERATORS.register_module("study_video_normalize_mapper")
class VideoNormalizeMapper(Mapper):
    def __init__(self, run_args, threads, **kwargs):
        super().__init__(**kwargs)
        self.args = run_args
        self.threads = threads

    def process_single(self, sample):
        source = Path(sample["videos"][0])
        if identity(source) != tuple(sample["identity"]):
            raise RuntimeError(f"Input changed after planning: {source}")
        target = self.args.output / "video" / f"{sample['id']}.mp4"
        pending = target.with_suffix(".part.mp4")
        before = usage()
        start = time.perf_counter()
        if "B" in self.args.variant:
            native_transcode(source, pending, self.threads)
            backend = "libav"
        else:
            call_cli(cli_command(ffmpeg(), source, pending, self.threads))
            backend = "cli"
        if identity(source) != tuple(sample["identity"]):
            raise RuntimeError(f"Input changed during processing: {source}")
        pending.replace(target)
        record_usage(before, self.args, start, source, target, backend, sample["shard"], sample["id"])
        sample["videos"] = [str(target)]
        return sample


def run_controls(jobs, args, workers, threads):
    """Run the pinned upstream planner and wrapper with the same codec settings."""
    paths = {stage: str(args.output / stage) for stage in ("scale", "pad")}
    options = dict(num_proc=workers, video_key="videos", skip_op_error=False)

    def child(stream, capture_stderr=False, overwrite_output=False):
        argv = stream.compile(cmd=ffmpeg(), overwrite_output=overwrite_output)
        source = Path(argv[argv.index("-i") + 1])
        expression = argv[argv.index("-filter_complex") + 1]
        mapped = argv[argv.index("-map") + 1]
        target = Path(argv[-2] if overwrite_output else argv[-1])
        if target.parent.name == "pad":
            if not expression.endswith(mapped):
                raise ValueError(f"Unexpected stock mapper graph {expression!r}")
            expression = expression[:-len(mapped)] + ",setsar=1" + mapped
        start = time.perf_counter()
        before = usage()
        error_log = call_cli(cli_command(ffmpeg(), source, target, threads, (expression, mapped)))
        record_usage(before, args, start, source, target, target.parent.name)
        return None, error_log if capture_stderr else None

    config = [
        {"video_ffmpeg_wrapped_mapper": {"filter_name": "scale", "filter_kwargs": SCALE,
                                         "save_dir": paths["scale"], **options}},
        {"video_ffmpeg_wrapped_mapper": {"filter_name": "pad", "filter_kwargs": PAD,
                                         "save_dir": paths["pad"], **options}},
    ]
    ops = [VideoFFmpegWrappedMapper(**item["video_ffmpeg_wrapped_mapper"]) for item in config]
    before = [op._name for op in ops]
    if args.variant == "auto":
        planned = fuse_operators(ops)
        identical = len(planned) == len(ops) and all(a is b for a, b in zip(planned, ops))
        ops = planned
    elif args.variant == "general":
        identical = False
        ops = [GeneralFusedOP(batch_size=1, fused_op_list=config, **options)]
    else:
        identical = True
    graph.nodes.OutputStream.run = child
    data = NestedDataset.from_list(jobs)
    result = data.process(ops)
    return result, {"input_ops": before, "output_ops": [op._name for op in ops],
                    "same_operator_objects": identical}


def run(args):
    cpus = sorted(map(int, args.cpus.split(",")))
    if not cpus or len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("CPU budget must contain distinct available Linux CPU IDs")
    if not 0 < args.workers <= len(cpus):
        raise ValueError("Worker count must be in [1, CPU budget]")
    os.sched_setaffinity(0, cpus)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "video").mkdir()
    datasets.disable_caching()
    datasets.disable_progress_bars()
    start = time.perf_counter()
    before = usage()
    manifest = json.loads(args.input.read_text(encoding="utf-8"))
    rows = manifest["rows"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Sample IDs must be unique")
    jobs, references = build_jobs(rows, manifest["assets"], "A" in args.variant)
    worker_count = min(args.workers, len(jobs))
    threads = max(1, len(cpus) // args.workers) if args.variant != "default" else None
    scheduled = assign(jobs, worker_count, "C" in args.variant)
    plan_s = time.perf_counter() - start
    control = None
    if args.variant in ("separate", "auto", "general"):
        result, control = run_controls(scheduled, args, worker_count, threads)
    else:
        dataset = NestedDataset.from_list(scheduled)
        mapper = VideoNormalizeMapper(args, threads, num_proc=worker_count, skip_op_error=False, video_key="videos")
        result = dataset.process([mapper])

    processed = {item["id"]: item["videos"][0] for item in result}
    if set(processed) != {job["id"] for job in jobs}:
        raise RuntimeError("Processed media job IDs differ from the plan")
    with (args.output / "output.jsonl").open("w", encoding="utf-8") as stream:
        for row, keys in zip(rows, references):
            outputs = [processed[key] for key in keys]
            if any(not Path(path).is_file() for path in outputs):
                raise RuntimeError(f"Missing output file for {row['id']}")
            stream.write(json.dumps(dict(row, videos=outputs), ensure_ascii=False) + "\n")
    elapsed = time.perf_counter() - start
    after = usage()
    dump(args.output / "run.json", {
        "variant": args.variant, "scenario": manifest["scenario"], "end_to_end_s": elapsed,
        "plan_s": plan_s, "samples": len(rows), "media_references": sum(map(len, references)),
        "media_jobs": len(jobs), "workers": worker_count, "cpus": cpus, "codec_threads": threads,
        "control": control, "jobs_by_shard": scheduled,
        "job_cpu_s": sum(b.ru_utime + b.ru_stime - a.ru_utime - a.ru_stime for a, b in zip(before, after)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=VARIANTS + CONTROLS)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--cpus", required=True)
    run(parser.parse_args())
