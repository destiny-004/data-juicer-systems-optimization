"""Prepare traceable clips from the W3C HTML video examples."""

import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

SOURCES = {
    "bunny": (
        "https://media.w3.org/2010/05/bunny/trailer.mp4",
        "b2ded9ae5a20fa36ca8cec49ef923bffb5e1a51d9e8c1f8336273d2fa9d35ff0",
    ),
    "sintel": (
        "https://media.w3.org/2010/05/sintel/trailer.mp4",
        "b670602fa00934ca27c4351bb0efe7ea7a07fae57284e44226025eeed7c51254",
    ),
}
SCENARIOS = {
    "short": (8, 2, 480),
    "main": (16, 4, 720),
    "large": (12, 6, 1080),
}


def work_root():
    return Path(os.environ.get("DJ_STUDY_HOME", Path.home() / ".cache/dj-course"))


def ffmpeg():
    override = os.environ.get("DJ_FFMPEG")
    if override:
        return str(Path(override).resolve())
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(root, scenario):
    source_dir = root / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    data_dir = root / "inputs" / scenario
    data_dir.mkdir(parents=True, exist_ok=True)
    count, length, height = SCENARIOS[scenario]
    source_info = {}
    for name, (url, expected_hash) in SOURCES.items():
        path = source_dir / f"{name}.mp4"
        if not path.exists():
            pending = path.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=60) as response, pending.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if sha256(pending) != expected_hash:
                raise ValueError(f"W3C source checksum mismatch for {url}")
            pending.replace(path)
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Cached W3C source checksum mismatch: {path}")
        source_info[name] = {"url": url, "sha256": actual_hash, "bytes": path.stat().st_size}
    records = []
    expected_frames = length * 24
    for index in range(count):
        name = tuple(SOURCES)[index % len(SOURCES)]
        start = 2 + (index // len(SOURCES)) * 3
        path = data_dir / f"{index:03d}-{name}.mp4"
        source = source_dir / f"{name}.mp4"
        if not path.exists():
            pending = path.with_suffix(".pending.mp4")
            command = [
                ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", str(start), "-threads", "2", "-i", str(source),
                "-map", "0:v:0", "-an", "-filter_threads", "2",
                "-vf", f"fps=24,scale=-2:{height}:flags=bicubic,setsar=1",
                "-frames:v", str(expected_frames), "-c:v", "libx264", "-threads", "2",
                "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(pending),
            ]
            subprocess.run(command, check=True)
            pending.replace(path)
        records.append({
            "id": path.stem, "videos": [str(path.resolve())], "source": name,
            "start_sec": start, "expected_frames": expected_frames,
            "input_height": height, "input_bytes": path.stat().st_size, "sha256": sha256(path),
        })
    dump(data_dir / "manifest.json", {"scenario": scenario, "sources": source_info, "records": records})
    return records


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+", choices=tuple(SCENARIOS))
    args = parser.parse_args()
    for name in args.scenarios:
        print(name, len(prepare(work_root(), name)), flush=True)
