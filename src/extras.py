"""Measure filter boundaries, distinct-core scaling and the 512-clip batch."""

import argparse
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from measure import FILTERS, TUNED, Variant, factorial, host_and_scratch, measure_groups

import av
import psutil

from experiment import command_output, cpu_budget
from prepare import ROOT, Segment, build, cut, write_manifest
from workload import SOURCES, dump, sha256, work_root

PARTS = ("filter", "scaling", "large", "area")
THRESHOLDS = (84, 48, 24, 12)


def large_manifest():
    expected = ROOT / "manifests" / "W6.json"
    if expected.is_file():
        return expected
    build("W2", 6)
    source_dir = work_root() / "sources"
    specs = ((12, 432, 240), (24, 640, 360), (48, 960, 540), (84, 1280, 720))
    sources = tuple(SOURCES)
    source_info = {name: {"url": url, "sha256": digest} for name, (url, digest) in SOURCES.items()}
    for name, entry in source_info.items():
        if sha256(source_dir / f"{name}.mp4") != entry["sha256"]:
            raise ValueError(f"Source differs for {name}")
    items = []
    for i, (frames, width, height) in enumerate(specs):
        for index in range(128):
            start = round(0.51 + 0.31 * (index // 2) + i * 0.61, 4)
            items.append(Segment(f"W6-{i}-{index:03}", sources[index % len(sources)], start,
                                 frames, width, height, str(i)))
    random.Random(912).shuffle(items)
    directory = ROOT / "media" / "W6"
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assets = dict(pool.map(lambda clip: cut(clip, source_dir, directory), items))
    rows = [{"id": clip.key, "videos": [clip.key], "source_film": clip.source, "source_start_s": clip.start} for clip in items]
    return write_manifest("W6", assets, rows, source_info)


def decode_source(asset):
    """Evaluate the same source frame-count criterion from decoded source frames."""
    with av.open(asset["path"]) as media:
        stream = media.streams.video[0]
        stream.codec_context.thread_count = 1
        frames = sum(1 for _ in media.decode(stream))
        if frames != asset["frames"]:
            raise ValueError(f"Decoded count differs from prepared metadata: {asset['path']}")


def filter_probe(cost):
    return decode_source if cost == "decode" else None


def sampled_memory(process):
    root = psutil.Process(process.pid)
    samples = []
    while process.is_alive():
        rss = pss = observed = 0
        try:
            members = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            break
        for member in members:
            try:
                info = member.memory_full_info()
            except psutil.NoSuchProcess:
                continue
            rss += info.rss
            pss += info.pss
            observed += 1
        samples.append({"monotonic": time.monotonic(), "rss_bytes": rss, "pss_bytes": pss, "processes": observed})
        time.sleep(.30)
    return samples


def filtering(root, scratch, repeats):
    path = build("W2-half", 6)
    cpus = cpu_budget(8)
    variants = [Variant(f"{cost}-{order}", "pipe-fifo", TUNED, order == "early", cost)
                for cost in ("metadata", "decode") for order in ("late", "early")]
    for i, threshold in enumerate(THRESHOLDS):
        measure_groups(root / "filter" / f"drop-{i*25}", path, scratch, cpus, variants, repeats, 668 + i,
                       ("source_frames", "le", threshold), probe_for=filter_probe)


def scalable_modes(budget):
    base, best = budget // 2, 3 * budget // 4
    return [Variant("base", "pipe-contiguous", (base, (2, 1, 2))),
            Variant("TQ", "pipe-fifo", (best, (1, 1, 2))),
            Variant("FTQ", "pipe-fifo", (best, (1, 1, 2)), True)]


def scaling(root, scratch, repeats):
    path = build("W2", 6)
    for budget in (4, 8, 16):
        measure_groups(root / "scaling" / f"cores-{budget}", path, scratch, cpu_budget(budget), scalable_modes(budget),
                       repeats, 996 + budget, FILTERS["W2"])


def large(root, scratch, repeats):
    measure_groups(root / "large", large_manifest(), scratch, cpu_budget(8), scalable_modes(8), repeats, 512,
                   FILTERS["W2"], watch=sampled_memory)


def area(root, scratch, repeats, binary):
    path = build("W2-half", 6)
    variants = [replace(v, name=("" if v.name == "base" else v.name) + "K", scaler="area", native_filter=True)
                for v in factorial()]
    variants = [replace(v, scaler="area") for v in factorial()] + variants
    binary = binary.resolve(strict=True)
    previous = os.environ.get("DJ_FFMPEG")
    os.environ["DJ_FFMPEG"] = str(binary)
    try:
        dump(root / "profile-binary.json", {"path": str(binary), "sha256": sha256(binary),
                                            "version": command_output([str(binary), "-version"])})
        # Retain the 1280×720 clips in both filter settings so the native path is exercised throughout.
        measure_groups(root / "area", path, scratch, cpu_budget(8), variants, repeats, 932,
                       ("source_frames", "ge", 24))
    finally:
        if previous is None:
            os.environ.pop("DJ_FFMPEG")
        else:
            os.environ["DJ_FFMPEG"] = previous


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--parts", choices=PARTS, nargs="+", default=list(PARTS[:3]))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--prepare-large", action="store_true")
    args = parser.parse_args()
    if args.prepare_large:
        print(large_manifest())
        raise SystemExit(0)
    if not args.evidence or args.repeats < 1 or ("area" in args.parts and not args.ffmpeg):
        parser.error("Choose an evidence directory, positive repeats and a custom FFmpeg binary for area")
    args.evidence = args.evidence.resolve()
    args.evidence.mkdir(parents=True)
    scratch = host_and_scratch(args.evidence, "extras")
    dump(args.evidence / "design.json", {"parts": args.parts, "repeats": args.repeats,
                                         "thresholds": THRESHOLDS, "resource_budgets": (4, 8, 16)})
    handlers = {"filter": filtering, "scaling": scaling, "large": large}
    for part in args.parts:
        if part == "area":
            area(args.evidence, scratch, args.repeats, args.ffmpeg)
        else:
            handlers[part](args.evidence, scratch, args.repeats)
    shutil.rmtree(scratch)
