"""Run and instrument a real Data-Juicer local video pipeline on Linux."""

import argparse
import json
import os
import re
import resource
import subprocess
import time
from pathlib import Path

import datasets
import ffmpeg as graph
import multiprocess
from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.base_op import OPERATORS, Mapper
from data_juicer.ops.mapper.video_ffmpeg_wrapped_mapper import VideoFFmpegWrappedMapper
from data_juicer.utils.constant import Fields
from data_juicer.utils.file_utils import transfer_filename

from workload import dump, ffmpeg

SCALE = {"w": 640, "h": 360, "flags": "bicubic", "force_original_aspect_ratio": "decrease",
         "force_divisible_by": 2}
PAD = {"w": 640, "h": 384, "x": "trunc((ow-iw)/4)*2", "y": "trunc((oh-ih)/4)*2", "color": "black"}
VARIANTS = ("base", "A", "B", "C", "AB", "AC", "BC", "ABC")
RU_FIELDS = ("ru_utime", "ru_stime", "ru_nvcsw", "ru_nivcsw", "ru_inblock", "ru_oublock",
             "ru_majflt", "ru_minflt")


@OPERATORS.register_module("study_fused_scale_pad_mapper")
class FusedScalePadMapper(Mapper):
    def __init__(self, save_dir, **kwargs):
        super().__init__(**kwargs)
        self.save_dir = save_dir

    def process_single(self, sample):
        inputs = sample.get(self.video_key) or []
        if not inputs:
            sample[Fields.source_file] = []
            return sample
        sample[Fields.source_file] = list(inputs)
        produced = {}
        for source in dict.fromkeys(inputs):
            target = transfer_filename(source, self._name, self.save_dir, scale=SCALE, pad=PAD)
            chain = graph.input(source).video.filter("scale", **SCALE).filter("pad", **PAD)
            chain.output(target).run(capture_stderr=True, overwrite_output=True)
            produced[source] = target
        sample[self.video_key] = [produced[source] for source in inputs]
        return sample


def difference(before, after):
    return {field[3:]: getattr(after, field) - getattr(before, field) for field in RU_FIELDS}


def append_json(path, obj):
    payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def instrument_ffmpeg(args, cpus):
    binary = ffmpeg()
    groups = [cpus[rank::args.workers] for rank in range(args.workers)]
    threads = max(1, len(cpus) // args.workers)

    def run(stream, capture_stderr=False, overwrite_output=False):
        argv = stream.compile(cmd=binary, overwrite_output=overwrite_output)
        source = argv[argv.index("-i") + 1]
        graph_arg = argv[argv.index("-filter_complex") + 1]
        mapped = argv[argv.index("-map") + 1]
        target = argv[-2] if overwrite_output else argv[-1]
        stage = Path(target).parent.name
        command = [binary, "-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-benchmark"]
        original_affinity = os.sched_getaffinity(0)
        active = original_affinity
        if "C" in args.variant:
            identity = multiprocess.current_process()._identity
            rank = (identity[-1] - 1) % args.workers if identity else 0
            active = set(groups[rank])
        if "B" in args.variant:
            command += ["-filter_complex_threads", "1", "-threads:v", str(threads)]
        command += ["-i", source, "-filter_complex", graph_arg, "-map", mapped, "-an",
                    "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "0",
                    "-pix_fmt", "yuv420p", "-enc_time_base", "1:12288"]
        if "B" in args.variant:
            command += ["-threads:v", str(threads)]
        if overwrite_output:
            command += ["-y"]
        command.append(target)
        start = time.perf_counter()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            if active != original_affinity:
                os.sched_setaffinity(0, active)
            result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finally:
            if active != original_affinity:
                os.sched_setaffinity(0, original_affinity)
        elapsed = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        output = result.stderr.decode(errors="replace")
        if result.returncode:
            raise RuntimeError(f"FFmpeg failed for {source}:\n{output}")
        bench = re.search(r"utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", output)
        rss = re.search(r"maxrss=(\d+)KiB", output)
        append_json(args.output / "ffmpeg.jsonl", {
            "stage": stage, "worker_pid": os.getpid(), "affinity": sorted(active), "graph": graph_arg,
            "args": command[1:], "source": Path(source).name, "target": Path(target).name,
            "seconds": elapsed, "input_bytes": Path(source).stat().st_size,
            "output_bytes": Path(target).stat().st_size, "rusage": difference(before, after),
            "ffmpeg_bench": [float(x) for x in bench.groups()] if bench else None,
            "ffmpeg_maxrss_kib": int(rss[1]) if rss else None,
        })
        return None, result.stderr if capture_stderr else None

    graph.nodes.OutputStream.run = run


def run_pipeline(args):
    cpus = sorted(map(int, args.cpus.split(",")))
    if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("CPU budget must contain distinct, available Linux CPU IDs")
    if args.workers < 1 or args.workers > len(cpus):
        raise ValueError("worker count must be in [1, CPU budget]")
    os.sched_setaffinity(0, cpus)
    args.output.mkdir(parents=True, exist_ok=False)
    datasets.disable_caching()
    datasets.disable_progress_bars()
    instrument_ffmpeg(args, cpus)
    options = dict(num_proc=args.workers, video_key="videos", skip_op_error=False)
    if "A" in args.variant:
        ops = [("fused", FusedScalePadMapper(str(args.output / "fused"), **options))]
    else:
        ops = [
            ("scale", VideoFFmpegWrappedMapper("scale", SCALE, save_dir=str(args.output / "scale"), **options)),
            ("pad", VideoFFmpegWrappedMapper("pad", PAD, save_dir=str(args.output / "pad"), **options)),
        ]
    start = time.perf_counter()
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    manifest = json.loads(args.input.read_text(encoding="utf-8"))
    records = manifest["records"]
    dataset = NestedDataset.from_list([{"id": r["id"], "videos": r["videos"]} for r in records])
    stages = {}
    for name, op in ops:
        stage_start = time.perf_counter()
        dataset = dataset.process([op])
        stages[name] = time.perf_counter() - stage_start
    rows = list(dataset)
    if [row["id"] for row in rows] != [record["id"] for record in records]:
        raise RuntimeError("Data-Juicer output IDs or order differ from the input")
    with (args.output / "output.jsonl").open("w", encoding="utf-8") as output:
        for row, record in zip(rows, records):
            paths = row["videos"]
            if len(paths) != 1 or not Path(paths[0]).is_file():
                raise RuntimeError(f"Missing mapped file for {row['id']}")
            output.write(json.dumps({"id": row["id"], "videos": paths,
                                     "source_video": record["videos"][0]}) + "\n")
    elapsed = time.perf_counter() - start
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    dump(args.output / "run.json", {
        "scenario": manifest["scenario"], "variant": args.variant, "workers": args.workers,
        "cpu_budget": cpus, "count": len(rows), "end_to_end_s": elapsed, "stages_s": stages,
        "main_rusage": difference(self_before, self_after),
        "child_rusage": difference(children_before, children_after),
        "max_main_rss_kib": self_after.ru_maxrss, "max_child_rss_kib": children_after.ru_maxrss,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--cpus", required=True)
    run_pipeline(parser.parse_args())
