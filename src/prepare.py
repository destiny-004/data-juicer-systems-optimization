"""Prepare larger, deterministic video workloads and a private ext4 media cache."""

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import av

from workload import SOURCES, dump, ffmpeg, prepare, sha256, work_root

ROOT = Path(os.environ.get("DJ_WORKLOAD_HOME", work_root() / "workloads"))
CASES = ("W1", "W2", "W2-shuffled", "W2-half", "W3", "W4", "W5")


@dataclass(frozen=True)
class Segment:
    key: str
    source: str
    start: float
    frames: int
    width: int
    height: int
    cohort: str


def workloads(case):
    if case == "W1":
        sizes = [(144, 36, 1280, 720)]
    elif case == "W2":
        sizes = [(48, 12, 432, 240), (48, 24, 640, 360), (48, 48, 960, 540), (48, 84, 1280, 720)]
    elif case == "W4":
        sizes = [(120, 12, 576, 324), (120, 24, 576, 324), (120, 48, 576, 324)]
    else:
        raise ValueError(f"Unknown controlled workload: {case}")
    segments = []
    for group, (count, frames, width, height) in enumerate(sizes):
        for index in range(count):
            key = f"{case}-{group}-{index:03d}"
            source = tuple(SOURCES)[index % len(SOURCES)]
            start = round(0.45 + (index // 2) * (0.29 if case == "W1" else 0.37) + group * 0.73, 4)
            segments.append(Segment(key, source, start, frames, width, height, str(group)))
    if case == "W4":
        random.Random(1212).shuffle(segments)
    return segments


def inspect_media(path, frames=None):
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        if frames is not None and stream.frames != frames:
            raise ValueError(f"{path} contains {stream.frames} frames, expected {frames}")
        return {
            "path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
            "frames": stream.frames, "width": stream.width, "height": stream.height,
            "fps": str(stream.average_rate), "color_range": stream.codec_context.color_range,
            "pixel_format": stream.codec_context.format.name, "sar": str(stream.sample_aspect_ratio),
        }


def cut(segment, source_dir, output_dir):
    target = output_dir / f"{segment.key}.mp4"
    if not target.exists():
        pending = target.with_suffix(".part.mp4")
        scale = (f"scale={segment.width}:{segment.height}:force_original_aspect_ratio=decrease:"
                 f"force_divisible_by=2,pad={segment.width}:{segment.height}:(ow-iw)/2:(oh-ih)/2")
        subprocess.run([
            ffmpeg(), "-nostdin", "-hide_banner", "-v", "error", "-y",
            "-ss", str(segment.start), "-threads:v", "1", "-i", str(source_dir / f"{segment.source}.mp4"),
            "-map", "0:v:0", "-an", "-filter_threads", "1", "-vf", f"fps=24,{scale},setsar=1",
            "-frames:v", str(segment.frames), "-c:v", "libx264", "-threads:v", "1",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-color_range", "tv", str(pending),
        ], check=True)
        pending.replace(target)
    return segment.key, dict(inspect_media(target, segment.frames), source=segment.source,
                             start_s=segment.start, cohort=segment.cohort, prepared_valid=True)


def write_manifest(case, assets, rows, source):
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Sample IDs must be unique")
    if len({asset["sha256"] for asset in assets.values()}) != len(assets):
        raise ValueError(f"{case} has duplicate encoded media across different asset keys")
    directory = ROOT / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case}.json"
    dump(path, {"case": case, "source": source, "assets": assets, "rows": rows})
    return path


def build_isolated(case, workers):
    """Keep decoder and Arrow thread pools from dataset preparation out of the benchmark parent."""
    path = ROOT / "manifests" / f"{case}.json"
    if not path.is_file() or case == "W3":
        subprocess.run([sys.executable, str(Path(__file__).resolve()), case, "--workers", str(workers)], check=True)
    return path


def build(case, workers):
    expected = ROOT / "manifests" / f"{case}.json"
    if expected.exists():
        if case != "W3" or "MOT17" in json.loads(expected.read_text(encoding="utf-8"))["source"].get("dataset", ""):
            return expected
    if case == "W5":
        from labeled import labeled_workload

        return labeled_workload(workers)
    if case == "W3":
        parent = json.loads(build("W5", workers).read_text(encoding="utf-8"))
        candidates = [row for row in parent["rows"] if len({int(box[0]) for box in row["source_gt"][0]}) >= 3]
        if len(candidates) < 64:
            raise ValueError("Expected at least 64 annotated clips with three ground-truth tracks")
        rows, assets = [], {}
        for row in random.Random(8).sample(candidates, 64):
            key = row["videos"][0]
            assets[key] = parent["assets"][key]
            object_ids = sorted({int(box[0]) for box in row["source_gt"][0]})[:3]
            for object_id in object_ids:
                track = [[box for box in frame if int(box[0]) == object_id] for frame in row["source_gt"]]
                rows.append(dict(row, id=f"{row['id']}-track{object_id}", track_id=object_id, source_gt=track))
        return write_manifest(case, assets, rows, parent["source"])
    if case in ("W2-shuffled", "W2-half"):
        parent = json.loads(build("W2", workers).read_text(encoding="utf-8"))
        if case == "W2-shuffled":
            rows = parent["rows"]
            random.Random(54).shuffle(rows)
        else:
            rows = [row for row in parent["rows"] if int(row["id"].split("-")[-1]) % 2 == 0]
        assets = {row["videos"][0]: parent["assets"][row["videos"][0]] for row in rows}
        return write_manifest(case, assets, rows, parent["source"])
    segments = workloads(case)
    source_dir = work_root() / "sources"
    if not all((source_dir / f"{name}.mp4").is_file() for name in SOURCES):
        prepare(work_root(), "short")
    source_info = {}
    for name, (url, digest) in SOURCES.items():
        path = source_dir / f"{name}.mp4"
        if sha256(path) != digest:
            raise ValueError(f"W3C source checksum mismatch: {path}")
        source_info[name] = {"url": url, "sha256": digest}
    output_dir = ROOT / "media" / case
    output_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        assets = dict(pool.map(lambda item: cut(item, source_dir, output_dir), segments))
    rows = [{"id": segment.key, "videos": [segment.key], "source_film": segment.source,
             "source_start_s": segment.start} for segment in segments]
    return write_manifest(case, assets, rows, source_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for case in args.cases:
        print(build(case, args.workers), flush=True)
