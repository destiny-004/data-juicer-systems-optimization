"""Analyze equal rejection fractions and frozen CPU-thread configurations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from analyze_review import load, lines, paired, save_csv


def analyze(root):
    results, medians, decoded, total = [], [], 0, 0
    all_sequences = {}
    for part in ("targets", "transfer"):
        if not (root / part / "observations.json").exists():
            continue
        records = load(root / part / "observations.json")
        total += len(records)
        cases = sorted({r["case"] for r in records})
        for case in cases:
            rows = [r for r in records if r["case"] == case]
            modes = (
                ("late", "early") if part == "targets" else ("6auto", "8auto", "6joint")
            )
            blocks = {r["block"] for r in rows}
            assert len(rows) == len(blocks) * len(modes)
            fingerprints = {}
            for row in rows:
                folder = root / part / "raw" / row["label"]
                jobs = lines(folder / "jobs.jsonl")
                run = load(folder / "run.json")
                manifest = (
                    f"{case}-r{row['block']:02}.json"
                    if part == "targets"
                    else case + ".json"
                )
                src = load(root / part / manifest)
                keep = [
                    r
                    for r in src["rows"]
                    if part == "transfer" or r["source_selection_flag"]
                ]
                ids = [r["id"] for r in lines(folder / "output.jsonl")]
                assert ids == [r["id"] for r in keep] and not run["dj_monitor"]
                expected = keep if row["variant"] == "early" else src["rows"]
                assert len(jobs) == len(expected) and {
                    j["asset_key"] for j in jobs
                } == {r["videos"][0] for r in expected}
                if part == "targets":
                    assert len(keep) * 4 == 3 * len(src["rows"])
                else:
                    all_sequences[case] = {
                        r.get("source_sequence", "OpenCV-vtest") for r in src["rows"]
                    }
                if (folder / "decoded.json").exists():
                    sig = load(folder / "decoded.json")
                    assert set(sig) == set(ids) and sig == fingerprints.setdefault(
                        row["block"], sig
                    )
                    decoded += len(sig)
            for mode in modes:
                group = [r for r in rows if r["variant"] == mode]
                assert {r["block"] for r in group} == blocks
                share = [
                    r["rejected_ffmpeg_cpu_share"]
                    for r in group
                    if "rejected_ffmpeg_cpu_share" in r
                ]
                medians.append(
                    dict(
                        part=part,
                        case=case,
                        variant=mode,
                        n=len(group),
                        jobs=group[0]["jobs"],
                        seconds=median(r["batch_s"] for r in group),
                        cpu_s=median(r["cpu_s"] for r in group),
                        skipped_media_cpu_share=median(share) if share else "",
                    )
                )
            for ref in modes[:-1]:
                results.append(
                    dict(
                        part=part, case=case, **paired(rows, ref, modes[-1], "batch_s")
                    )
                )
    assert not any(
        a & b
        for k, a in all_sequences.items()
        for j, b in all_sequences.items()
        if j != k
    )
    out = root / "results"
    out.mkdir(exist_ok=True)
    save_csv(out / "medians.csv", medians)
    save_csv(out / "contrasts.csv", results)
    (out / "audit.json").write_text(
        json.dumps(
            dict(
                timed_trials=total,
                decoded_rows=decoded,
                independent_transfer_sequences={
                    k: sorted(v) for k, v in all_sequences.items()
                },
                passed=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    analyze(parser.parse_args().evidence)
