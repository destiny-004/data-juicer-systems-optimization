"""Verify committed video outputs, sample metadata and bounded rewrite invariants."""

import concurrent.futures
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from policy import Predicate, legal_order
from verify import read_jsonl


def video_signature(path):
    digest = hashlib.sha256()
    frame_count = 0
    with av.open(path) as file:
        if len(file.streams.video) != 1 or len(file.streams.audio) != 0:
            raise ValueError(f"Unexpected output stream layout for {path}")
        stream = file.streams.video[0]
        if (stream.width, stream.height, stream.codec_context.format.name) != (640, 384, "yuv420p"):
            raise ValueError(f"Incorrect video geometry or pixel format for {path}")
        if stream.sample_aspect_ratio != 1:
            raise ValueError(f"Expected square pixel output for {path}")
        stream.codec_context.thread_count = 1
        for frame_count, frame in enumerate(file.decode(stream), 1):
            if Fraction(frame.pts) * frame.time_base != Fraction(frame_count - 1, 24):
                raise ValueError(f"Incorrect presentation time in {path} at frame {frame_count}")
            for plane in frame.planes:
                pixels = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
                digest.update(pixels[:, :plane.width].tobytes())
    return {"frames": frame_count, "sha256": digest.hexdigest()}


def validate(input_path, output_path, predicate=None, threads=6):
    manifest = json.loads(input_path.read_text(encoding="utf-8"))
    want = []
    for sample in manifest["rows"]:
        asset = manifest["assets"][sample["videos"][0]]
        entry = dict(sample, source_frames=asset["frames"], output_width=640, output_height=384)
        if predicate is None or predicate.matches(entry):
            want.append(entry)
    got = read_jsonl(output_path)
    if len(got) != len(want):
        raise RuntimeError("Output cardinality changed")
    for ref, row in zip(want, got):
        if dict(row, videos=ref["videos"]) != ref or len(row["videos"]) != 1:
            raise RuntimeError(f"Sample identity or annotation differs for {ref['id']}")
    unique = list(dict.fromkeys(row["videos"][0] for row in got))
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as pool:
        signatures = dict(zip(unique, pool.map(video_signature, unique)))
    result = {}
    for row in got:
        sig = signatures[row["videos"][0]]
        if sig["frames"] != row["source_frames"]:
            raise RuntimeError(f"Frame count differs for {row['id']}")
        result[row["id"]] = sig
    return result, len(unique)


def formal_checks():
    import z3

    before, after, threshold = z3.Ints("source_before source_after threshold")
    checks = {}
    for relation in ("ge", "le", "eq"):
        left = {"ge": before >= threshold, "le": before <= threshold, "eq": before == threshold}[relation]
        right = {"ge": after >= threshold, "le": after <= threshold, "eq": after == threshold}[relation]
        solver = z3.Solver()
        solver.add(before == after, z3.Xor(left, right))
        checks[f"source_invariant_{relation}"] = str(solver.check())
    a, b, c, d = z3.BitVecs("a b c d", 8)
    narrow = z3.LShR(sum(z3.ZeroExt(8, x) for x in (a, b, c, d)) + 2, 2)
    wide = z3.LShR(sum(z3.ZeroExt(24, x) for x in (a, b, c, d)) + 2, 2)
    same = z3.Solver()
    same.add(z3.ZeroExt(16, narrow) != wide)
    checks["box2_rounding_width"] = str(same.check())
    if set(checks.values()) != {"unsat"}:
        raise RuntimeError(f"Unexpected formal counterexample: {checks}")
    stable = Predicate("annotation_instances", "ge", 12)
    derived = Predicate("output_width", "ge", 600)
    guards = {
        "stable_source_field": legal_order(stable, True, True),
        "mapper_written_field": legal_order(derived, True, True),
        "unvalidated_input": legal_order(stable, True, False),
        "intermediate_exposed": legal_order(stable, True, True, expose_intermediate=True),
    }
    if guards != {"stable_source_field": "before", "mapper_written_field": "after",
                  "unvalidated_input": "after", "intermediate_exposed": "after"}:
        raise RuntimeError(f"Unexpected planning guard decisions: {guards}")
    return {"z3_version": z3.get_version_string(), "counterexample_queries": checks, "guards": guards}
