"""Describe real clips and controlled reference and ordering scenarios."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import av

from workload import dump, ffmpeg, prepare, sha256, work_root

SCENARIOS = ("main", "mixed", "shuffled", "shared", "micro")
TITLES = {"bunny": "Big Buck Bunny", "sintel": "Sintel"}


def describe(path, path_hash=None):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return {"path": str(path), "sha256": path_hash or sha256(path), "bytes": path.stat().st_size,
                "frames": stream.frames, "width": stream.width, "height": stream.height,
                "fps": str(stream.average_rate), "sample_aspect_ratio": str(stream.sample_aspect_ratio)}


def prepared_clips(name, limit=None):
    source_manifest = work_root() / "inputs" / name / "manifest.json"
    if not source_manifest.exists():
        prepare(work_root(), name)
    records = json.loads(source_manifest.read_text(encoding="utf-8"))["records"][:limit]
    assets = {}
    for record in records:
        path = Path(record["videos"][0])
        asset = describe(path, record["sha256"])
        if asset["frames"] != record["expected_frames"] or asset["fps"] != "24":
            raise ValueError(f"Unexpected geometry for {path}")
        assets[f"{name}-{record['id']}"] = dict(asset, source=record["source"],
                                                start_sec=record["start_sec"], input_case=name)
    return assets


def micro_clips(directory):
    assets = {}
    offsets = (0, 0.33, 0.67, 1.0)
    for parent, info in prepared_clips("short").items():
        for index, start in enumerate(offsets):
            key = f"{parent}-cut{index}"
            path = directory / f"{key}.mp4"
            if not path.exists():
                pending = path.with_suffix(".part.mp4")
                subprocess.run([
                    ffmpeg(), "-nostdin", "-hide_banner", "-v", "error", "-y",
                    "-ss", str(start), "-threads:v", "1", "-i", info["path"], "-an",
                    "-frames:v", "12", "-c:v", "libx264", "-threads:v", "1", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", str(pending),
                ], check=True)
                pending.replace(path)
            desc = describe(path)
            if desc["frames"] != 12:
                raise RuntimeError(f"Micro clip must contain 12 frames: {path}")
            assets[key] = dict(desc, source=info["source"], start_sec=info["start_sec"] + start,
                               input_case="micro", parent_asset=parent)
    return assets


def make_rows(assets, repetitions):
    rows = []
    for key, media in assets.items():
        tags = (
            ("title", TITLES[media["source"]]),
            ("source_segment", f"{TITLES[media['source']]}, excerpt at {media['start_sec']} s"),
            ("geometry", f"{media['width']}×{media['height']}, {media['frames']} frames"),
        )
        for slot, (kind, text) in enumerate(tags[:repetitions]):
            rows.append({"id": f"{key}-ref{slot}", "videos": [key], "text": text, "text_view": kind})
    return rows


def prepare_scenario(scenario):
    directory = work_root() / "fusion-inputs" / scenario
    directory.mkdir(parents=True, exist_ok=True)
    if scenario == "main":
        assets = prepared_clips("main")
    elif scenario == "micro":
        assets = micro_clips(directory)
    else:
        count = 4 if scenario == "shared" else 8
        assets = {key: value for name in ("short", "main", "large")
                  for key, value in prepared_clips(name, count).items()}
    rows = make_rows(assets, 3 if scenario == "shared" else 1)
    if scenario == "shuffled":
        random.Random(1249).shuffle(rows)
    path = directory / "manifest.json"
    dump(path, {"scenario": scenario, "assets": assets, "rows": rows,
                "annotation_design": "controlled metadata views derived from public movie clips"})
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+", choices=SCENARIOS)
    for name in parser.parse_args().scenarios:
        print(prepare_scenario(name), flush=True)
