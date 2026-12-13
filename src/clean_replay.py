"""Replay the unified entry point with an empty venv, media cache and results."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(output, cache):
    project = Path(__file__).resolve().parents[1]
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="dj-clean-") as tmp:
        root = Path(tmp)
        checkout, work = root / "source", root / "work"
        checkout.mkdir()
        for name in ("reproduce.sh", "requirements.lock"):
            shutil.copy2(project / name, checkout / name)
        shutil.copytree(project / "src", checkout / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(project / "fixtures/w5", checkout / "fixtures/w5")
        (work / "tools").mkdir(parents=True)
        shutil.copy2(cache / "tools/uv", work / "tools/uv")
        (work / "uv-cache").symlink_to(cache / "uv-cache", target_is_directory=True)
        shutil.copytree(cache / "sources", work / "sources")
        source_workloads = Path(os.environ.get("DJ_WORKLOAD_HOME", cache / "workloads"))
        replay_workloads = work / "workloads"
        shutil.copytree(
            source_workloads / "downloads/mot17", replay_workloads / "downloads/mot17"
        )
        empty = {
            n: not (work / n).exists()
            for n in ("venv", "workloads/media", "workloads/manifests", "workloads/runs")
        }
        assert all(empty.values()) and not (checkout / "evidence").exists()
        measured = output / "measured"
        study = measured / "main"
        env = dict(
            os.environ,
            DJ_STUDY_HOME=str(work),
            DJ_WORKLOAD_HOME=str(replay_workloads),
            DJ_SKIP_BOOTSTRAP="0",
            DJ_REQUIREMENTS="requirements.lock",
            UV_OFFLINE="1",
            PYTHONPATH="",
            PYTHONNOUSERSITE="1",
            DJ_REENCODE_W5="0",
            HF_HOME=str(root / "hf"),
            XDG_CACHE_HOME=str(root / "cache"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        cmd = ["bash", "reproduce.sh", "smoke", str(measured)]
        with (output / "replay.log").open("w") as log:
            subprocess.run(
                cmd,
                cwd=checkout,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        freeze = subprocess.check_output(
            [work / "tools/uv", "pip", "freeze", "--python", work / "venv/bin/python"],
            text=True,
        )
        (output / "installed.txt").write_text(freeze)
        locked = set((checkout / "requirements.lock").read_text().lower().splitlines())
        assert locked <= set(freeze.lower().splitlines()), locked - set(
            freeze.lower().splitlines()
        )
        compared = {}
        for case in ("W2", "W5"):
            new = load(replay_workloads / "manifests" / (case + ".json"))
            old = load(project / "evidence/main" / case / "input.json")
            before = {k: v["sha256"] for k, v in old["assets"].items()}
            after = {k: v["sha256"] for k, v in new["assets"].items()}
            assert before == after and new["rows"] == old["rows"]
            compared[case] = len(after)
        checks = load(study / "W5/correctness.json")
        gold = load(project / "evidence/main/W5/correctness.json")[0]["signatures"]
        assert len(checks) == 10 and all(r["signatures"] == gold for r in checks)
        audit = load(study / "results/audit.json")
        differences = sum(r["difference_count"] for r in audit["usage_audit"])
        record = dict(
            command=cmd,
            initial_absence=empty,
            checkout=str(checkout),
            locked=len(locked),
            w5_media_source="published pre-benchmark input bytes; annotation rows reconstructed from source blobs",
            cached_downloads=[
                "uv",
                "uv package cache",
                "original W3C MP4s",
                "original MOT17 Git blobs",
            ],
            network_for_uv="offline",
            input_hashes=compared,
            conditions=len(checks),
            verified_output_rows=len(gold) * len(checks),
            run_audit=audit,
            switch_counter_differences=differences,
            passed=True,
        )
        (output / "audit.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "--download-cache",
        type=Path,
        default=Path(os.environ.get("DJ_STUDY_HOME", Path.home() / ".cache/dj-course")),
    )
    args = p.parse_args()
    replay(args.evidence.resolve(), args.download_cache.resolve())
