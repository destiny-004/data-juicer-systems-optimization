"""Prepare annotated non-overlapping clips from a pinned public MOT17 preview mirror."""

import base64
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import urllib.request
from fractions import Fraction
from pathlib import Path

import av

from prepare import ROOT, inspect_media, write_manifest
from workload import sha256

API = "https://api.github.com/repos/fragompul/edge-multi-object-tracking/git/blobs"
MANIFEST_BLOB = "3d38c7ab67cf73cb388b20d405cf08025f2adb83"
SOURCES = {
    "MOT17-02": ("ce5f23d44a27b71df0bd0d793df302d2e3aa46cc", "4ffeb580b88a1af3c4ddacd804e7ecefdaad2e09"),
    "MOT17-04": ("b47bf92d3536e4ecbe7a0373a6cc9e2e4142b39d", "c856497b54dfe45488bb1b6b337055c600d458fc"),
    "MOT17-05": ("17c45a705361f755647e0b5ca9d924f31a51c129", "259efff8adef27de7a8d30075407c288231fe90f"),
    "MOT17-09": ("f7a345803af671fe156cd1ada93cd1675c79de44", "84b8e7a1488801aae18b0f4e80a27ffee9d59c57"),
    "MOT17-10": ("be27ea718033e06bdeb4a593b64b8ac1e8b564b5", "bc127bca0c55acf50791cbacdff361c528f8a27b"),
    "MOT17-11": ("2ea49d453c406fb66ac8e94ed45d69d0ce5dd34c", "d6d2a481b3249f8f887ba7b6a890a5455c836988"),
    "MOT17-13": ("ac1cafe4176cb52f75e0a1f1f51ecd149ca9bb8d", "37ee9cf8da25b856eeaaa8ab463121e05b5a188a"),
}
FRAME_TIME = Fraction(1, 24)


def verify_blob(data, blob):
    prefix = f"blob {len(data)}\0".encode()
    if hashlib.sha1(prefix + data).hexdigest() != blob:
        raise ValueError(f"GitHub object checksum mismatch for {blob}")


def fetch(name, blob):
    folder = ROOT / "downloads" / "mot17"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.is_file():
        verify_blob(path.read_bytes(), blob)
        return path
    request = urllib.request.Request(f"{API}/{blob}", headers={"User-Agent": "data-juicer-course-reproduction"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                data = base64.b64decode(json.load(response)["content"])
            break
        except (OSError, KeyError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 << attempt)
    verify_blob(data, blob)
    pending = path.with_suffix(path.suffix + ".download")
    pending.write_bytes(data)
    pending.replace(path)
    return path


def encode_clip(path, frames):
    pending = path.with_suffix(".part.mp4")
    with av.open(str(pending), "w", format="mp4") as file:
        stream = file.add_stream("libx264", rate=24, options={"preset": "veryfast", "crf": "20"})
        stream.width, stream.height = frames[0].width, frames[0].height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.sample_aspect_ratio = Fraction(1, 1)
        stream.codec_context.color_range = 1
        for index, frame in enumerate(frames):
            frame.pts, frame.time_base = index, FRAME_TIME
            file.mux(stream.encode(frame))
        file.mux(stream.encode(None))
    pending.replace(path)


def materialize(item):
    name, meta = item
    video_blob, gt_blob = SOURCES[name]
    video = fetch(f"{name}.mp4", video_blob)
    labels = fetch(f"{name}.json", gt_blob)
    annotations = json.loads(labels.read_text(encoding="utf-8"))["gt"]
    with av.open(str(video)) as original:
        frames = list(original.decode(video=0))
    if len(frames) != len(annotations) or len(frames) != meta["frames"]:
        raise ValueError(f"Unaligned frames and ground truth for {name}")
    directory = ROOT / "media" / "W5"
    directory.mkdir(parents=True, exist_ok=True)
    fixture = Path(__file__).resolve().parents[1] / "fixtures/w5"
    use_fixture = (fixture/"sha256.json").is_file() and os.environ.get("DJ_REENCODE_W5") != "1"
    hashes = json.loads((fixture/"sha256.json").read_text()) if use_fixture else {}
    rows, assets = [], {}
    offset = 0
    widths = (6, 8, 10)
    while offset + 6 <= len(frames):
        count = min(widths[len(rows) % len(widths)], len(frames) - offset)
        stop = offset + count
        key = f"{name}-{offset:04d}"
        clip = directory / f"{key}.mp4"
        if not clip.exists():
            if use_fixture:
                src = fixture / clip.name
                if sha256(src) != hashes[key]:
                    raise ValueError(f"Published benchmark input differs: {key}")
                pending = clip.with_suffix(".part.mp4")
                shutil.copyfile(src, pending)
                pending.replace(clip)
            else:
                encode_clip(clip, frames[offset:stop])
        assets[key] = dict(inspect_media(clip, count), source=name, source_preview_index=offset,
                           cohort=meta["camera"], prepared_valid=True)
        if use_fixture and assets[key]["sha256"] != hashes[key]:
            raise ValueError(f"Cached W5 clip differs from published input: {key}. Use a fresh DJ_STUDY_HOME.")
        frame_gt = annotations[offset:stop]
        rows.append({
            "id": key, "videos": [key], "source_sequence": name, "source_fps": meta["fps"],
            "source_preview_index": offset, "source_preview_stop": stop,
            "source_width": meta["width"], "source_height": meta["height"],
            "annotation_instances": len(frame_gt[0]),
            "source_gt": frame_gt,
        })
        offset = stop
    provenance = {
        "video_url": f"{API}/{video_blob}", "video_sha256": sha256(video),
        "annotation_url": f"{API}/{gt_blob}", "annotation_sha256": sha256(labels),
        "annotation_field": "gt", "frames": len(frames), "source_meta": meta,
    }
    return name, assets, rows, provenance


def labeled_workload(workers):
    path = fetch("manifest.json", MANIFEST_BLOB)
    sequence_meta = {row["id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["sequences"]}
    groups, rows = {}, []
    metadata = {"dataset": "MOT17 train previews from EMOT", "manifest_url": f"{API}/{MANIFEST_BLOB}",
                "manifest_sha256": sha256(path), "license": "CC BY-NC-SA 3.0", "sequences": {}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, workers)) as pool:
        for name, assets, samples, provenance in pool.map(materialize, sorted(sequence_meta.items())):
            groups.update(assets)
            rows.extend(samples)
            metadata["sequences"][name] = provenance
    return write_manifest("W5", groups, rows, metadata)
