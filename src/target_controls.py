"""Matched 25% rejection masks and out-of-calibration thread transfer."""

import argparse
import os
import random
import shutil
import tempfile
import urllib.request
from pathlib import Path

from measure import AUTO, JOINT, ROOT, Variant, build, cpu_budget, load, trial
import av
from labeled import encode_clip
from policy import Predicate
from prepare import inspect_media
from review import check_pixels, check_rows
from verify import read_jsonl
from workload import dump, sha256

VTEST_URL = "https://api.github.com/repos/opencv/opencv/contents/samples/data/vtest.avi?ref=4.10.0"
VTEST_SHA = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"


def surveillance(scratch):
    source = Path(os.environ.get("DJ_VTEST", scratch / "vtest.avi"))
    if not source.is_file():
        request = urllib.request.Request(
            VTEST_URL,
            headers={
                "Accept": "application/vnd.github.raw+json",
                "User-Agent": "dj-course",
            },
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            source.write_bytes(response.read())
    if sha256(source) != VTEST_SHA:
        raise ValueError("OpenCV vtest checksum differs")
    assets, rows, frames = {}, [], []
    with av.open(str(source)) as capture:
        for frame in capture.decode(video=0):
            frames.append(frame)
            if len(frames) < 16:
                continue
            key = f"vtest-{len(rows):03}"
            target = scratch / (key + ".mp4")
            encode_clip(target, frames)
            assets[key] = dict(inspect_media(target, 16), prepared_valid=True)
            rows.append(dict(id=key, videos=[key], source_first_frame=len(rows) * 16))
            frames = []
    return dict(
        case="OpenCV-vtest",
        source={
            "url": VTEST_URL,
            "sha256": VTEST_SHA,
            "unused_tail_frames": len(frames),
        },
        rows=rows,
        assets=assets,
    )


def run_part(root, scratch, part, repeats):
    root.mkdir(parents=True)
    rng = random.Random(33861 if part == "targets" else 7793)
    cpus = cpu_budget(8)
    rule = (
        ("source_selection_flag", "eq", 1)
        if part == "targets"
        else ("source_frames", "ge", 0)
    )
    if part == "targets":
        base = load(build("W2-half", 4))
        rows = list(base["rows"])
        rng.shuffle(rows)
        ranked = sorted(rows, key=lambda r: base["assets"][r["videos"][0]]["frames"])
        count = len(rows) // 4
        cases = ("low", "random", "high")
        modes = {
            k: Variant(k, "pipe-fifo", JOINT, k == "early") for k in ("late", "early")
        }
    else:
        base = load(build("W5", 4))
        sources = {"OpenCV-vtest": surveillance(scratch)}
        for camera in ("static", "moving"):
            rows = [
                r
                for r in base["rows"]
                if base["assets"][r["videos"][0]]["cohort"] == camera
            ]
            assets = {r["videos"][0]: base["assets"][r["videos"][0]] for r in rows}
            sources[camera] = dict(
                case=camera, rows=rows, assets=assets, source=base["source"]
            )
        cases = tuple(sources)
        modes = {
            name: Variant(name, "pipe-fifo", setting)
            for name, setting in (
                ("6auto", (6, (0, 0, 0))),
                ("8auto", AUTO),
                ("6joint", JOINT),
            )
        }
    results = []
    for block in range(1, repeats + 1):
        if part == "targets":
            subsets = {
                "low": ranked[:count],
                "high": ranked[-count:],
                "random": random.Random(45100 + block).sample(rows, count),
            }
            sources = {}
            for name, subset in subsets.items():
                reject = {r["id"] for r in subset}
                sources[name] = dict(
                    base,
                    rows=[
                        dict(r, source_selection_flag=int(r["id"] not in reject))
                        for r in rows
                    ],
                )
        manifests = {}
        for name, source in sources.items():
            path = root / (
                f"{name}-r{block:02}.json" if part == "targets" else name + ".json"
            )
            if not path.exists():
                dump(path, source)
            manifests[name] = path
        pairs = [(c, m) for c in cases for m in modes]
        signatures = {}
        for pos, (case, mode) in enumerate(rng.sample(pairs, len(pairs)), 1):
            label = f"r{block:02}-s{pos:02}-{case}-{mode}"
            folder = root / "raw" / label
            obs, out = trial(
                folder,
                scratch,
                manifests[case],
                cpus,
                modes[mode],
                label,
                rule,
                monitor=False,
            )
            src = sources[case]
            kept = check_rows(src, out / "output.jsonl", Predicate(*rule))
            if block == 1 or part == "targets":
                signatures[case] = check_pixels(
                    folder, manifests[case], out, Predicate(*rule), signatures.get(case)
                )
            jobs = read_jsonl(out / "jobs.jsonl")
            want = {
                r["videos"][0]
                for r in src["rows"]
                if mode != "early" or r["source_selection_flag"]
            }
            assert {j["asset_key"] for j in jobs} == want and len(jobs) == len(want)
            row = dict(
                case=case,
                variant=mode,
                block=block,
                batch_s=obs["seconds"],
                cpu_s=obs["cpu_s"],
                rows=kept,
                jobs=len(jobs),
                label=label,
            )
            if part == "targets" and mode == "late":
                reject = {
                    r["videos"][0]
                    for r in src["rows"]
                    if not r["source_selection_flag"]
                }
                cpu = {
                    j["asset_key"]: j["child_usage"]["utime"]
                    + j["child_usage"]["stime"]
                    for j in jobs
                }
                row["rejected_ffmpeg_cpu_share"] = sum(cpu[k] for k in reject) / sum(
                    cpu.values()
                )
            results.append(row)
            dump(root / "observations.json", results)
            shutil.rmtree(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("targets", "transfer"),
        default=["targets", "transfer"],
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeat count must be positive")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="controls-", dir=runs) as folder:
        for part in args.parts:
            run_part(args.evidence.resolve() / part, Path(folder), part, args.repeats)
