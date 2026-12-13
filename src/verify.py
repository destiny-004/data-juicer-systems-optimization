"""Check decoded frames and timestamps, plus a bounded padding contract."""

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

from workload import dump, ffmpeg


def fingerprint(path, expected):
    command = [
        ffmpeg(), "-nostdin", "-v", "error", "-threads:v", "2", "-i", path, "-map", "0:v:0",
        "-an", "-fps_mode", "passthrough", "-threads:v", "1", "-pix_fmt", "yuv420p",
        "-f", "framehash", "-hash", "sha256", "-",
    ]
    stream = subprocess.check_output(command, text=True)
    headers = [line for line in stream.splitlines() if line.startswith("#")]
    frames = [line.split(",") for line in stream.splitlines() if line and not line.startswith("#")]
    assert "#dimensions 0: 640x384" in headers, (path, headers)
    assert "#tb 0: 1/24" in headers, (path, headers)
    assert len(frames) == expected, (path, len(frames), expected)
    assert all(int(row[2]) == i and int(row[3]) == 1 and int(row[4]) == 368640
               for i, row in enumerate(frames)), path
    return {
        "frames": len(frames), "width": 640, "height": 384, "time_base": "1/24",
        "first_pts": int(frames[0][2]), "last_pts": int(frames[-1][2]),
        "sar": next(line.split(": ", 1)[1] for line in headers if line.startswith("#sar")),
        "framehash_sha256": hashlib.sha256(stream.encode()).hexdigest(),
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate(manifest_path, run_dir, jobs=4):
    records = json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
    output = read_jsonl(run_dir / "output.jsonl")
    expected = [(r["id"], r["videos"][0]) for r in records]
    if [(r["id"], r["source_video"]) for r in output] != expected:
        raise ValueError(f"Manifest or order mismatch: {run_dir}")

    def check(pair):
        row, spec = pair
        return dict(id=row["id"], **fingerprint(row["videos"][0], spec["expected_frames"]))

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(check, zip(output, records)))


def prove_padding():
    import z3

    width, height, x, y = z3.Ints("width height x y")
    canvas_w, canvas_h = 640, 384
    align_x = ((canvas_w - width) / 4) * 2
    align_y = ((canvas_h - height) / 4) * 2
    shape = [width >= 2, height >= 2, width <= canvas_w, height <= canvas_h,
             width % 2 == 0, height % 2 == 0]
    inside_input = z3.And(x >= 0, x < width, y >= 0, y < height)
    inside_canvas = z3.And(x >= 0, x < canvas_w, y >= 0, y < canvas_h)
    inside_roi = z3.And(align_x <= x, x < align_x + width, align_y <= y, y < align_y + height)
    pixel = z3.Function("pixel", z3.IntSort(), z3.IntSort(), z3.IntSort())
    # The lossless intermediate is modeled as preserving each decoded sample.
    intermediate = z3.Function("intermediate", z3.IntSort(), z3.IntSort(), z3.IntSort())
    u, v = z3.Ints("u v")
    lossless = z3.ForAll([u, v], intermediate(u, v) == pixel(u, v))
    black = z3.Int("black")
    fused = z3.If(inside_roi, pixel(x - align_x, y - align_y), black)
    two_pass = z3.If(inside_roi, intermediate(x - align_x, y - align_y), black)
    claims = {
        "offsets_even_and_inside_canvas": z3.And(
            align_x >= 0, align_y >= 0, align_x % 2 == 0, align_y % 2 == 0,
            align_x + width <= canvas_w, align_y + height <= canvas_h,
        ),
        "no_scaled_pixel_cropped": z3.Implies(inside_input, z3.And(
            x + align_x >= 0, x + align_x < canvas_w, y + align_y >= 0, y + align_y < canvas_h,
        )),
        "matching_pixels_given_lossless_boundary": z3.Implies(inside_canvas, fused == two_pass),
    }
    results = {}
    for name, claim in claims.items():
        solver = z3.Solver()
        solver.add(*shape, lossless, z3.Not(claim))
        result = solver.check()
        if result != z3.unsat:
            raise RuntimeError(f"{name}: {result}")
        results[name] = str(result)
    return {"z3": z3.get_version_string(), "counterexamples": results,
            "model": "even scaled image fits canvas; lossless intermediate preserves pixel samples"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dump(args.output, prove_padding())
