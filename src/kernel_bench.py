"""Benchmark the new area/letterbox kernel on real decoded frames."""

import argparse
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path

import av
import numpy as np

from codec import open_graph
from native import build_kernel, load_kernel
from prepare import ROOT, build_isolated as build
from workload import dump


def digest(frame):
    result = hashlib.sha256()
    for plane in frame.planes:
        pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
        result.update(pixels[:, :plane.width].tobytes())
    return result.hexdigest()


def bench(folder, repeats):
    folder.mkdir(parents=True, exist_ok=False)
    library = ROOT / "build" / "box2.so"
    build_cmd = build_kernel(library)
    scalar, _ = load_kernel(library, force_scalar=True)
    vector, arch = load_kernel(library)
    inputs = json.loads(build("W1", 6).read_text(encoding="utf-8"))
    cases = list(inputs["assets"].values())[::9][:16]
    frames = []
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with av.open(cases[0]["path"]) as container:
        reference_graph = open_graph(container.streams.video[0], "area", 1)
    for item in cases:
        with av.open(item["path"]) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            for index, frame in enumerate(container.decode(stream)):
                if index in (0, 11, 23, 35):
                    frames.append(frame)
    def stock(frame):
        reference_graph.vpush(frame)
        return reference_graph.vpull()

    implementations = {"stock": stock, "scalar": scalar, "vector": vector}
    reference = [digest(stock(frame)) for frame in frames]
    for name, function in implementations.items():
        if [digest(function(frame)) for frame in frames] != reference:
            raise RuntimeError(f"Kernel pixels differ from stock libavfilter for {name}")
    results = []
    order = random.Random(1212)
    traversals = 24
    for round_number in range(1, repeats + 1):
        for name in order.sample(list(implementations), len(implementations)):
            function = implementations[name]
            start = time.perf_counter()
            for _ in range(traversals):
                for frame in frames:
                    function(frame)
            elapsed = time.perf_counter() - start
            results.append({"round": round_number, "method": name, "seconds": elapsed,
                            "us_per_frame": elapsed / (len(frames) * traversals) * 1e6})
    dump(folder / "kernel.json", {
        "arch": arch, "verified_frame_count": len(frames), "frame_hashes": reference,
        "input_sha256": [item["sha256"] for item in cases], "traversals": traversals,
        "compile_command": build_cmd, "results": results,
        "median_us_per_frame": {name: statistics.median(row["us_per_frame"] for row in results if row["method"] == name)
                                for name in implementations},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    arguments = parser.parse_args()
    bench(arguments.evidence, arguments.repeats)
