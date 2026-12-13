"""Sample the real Data-Juicer strong baseline with a symbolized optimized FFmpeg."""

import argparse
import gzip
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from measure import FILTERS, TUNED, JOINT, Variant, child, host_and_scratch, trial

import matplotlib.pyplot as plt

from checks import validate
from experiment import command_output, cpu_budget
from policy import Predicate
from prepare import build_isolated as build
from profile_stacks import collapsed, draw, sample_stacks
from mechanisms import namespace
from summarize_mechanisms import table
from workload import dump, ffmpeg, sha256


def inherit(command, output):
    with output.open("wb") as sink:
        subprocess.run(command, stdout=sink, stderr=subprocess.STDOUT, check=True)


def compress(source, destination):
    with source.open("rb") as data, gzip.open(destination, "wb", compresslevel=6) as output:
        shutil.copyfileobj(data, output)


def symbol_report(folder, binary, mode="base"):
    path = folder / "stacks.txt.gz"
    inclusive, leaf, threads, rows = Counter(), Counter(), Counter(), []
    total = mapped = with_symbol = 0
    for command, frames in sample_stacks(path):
        total += 1
        if not frames or Path(frames[0][1]).name != binary.name:
            continue
        mapped += 1
        threads[command] += 1
        symbol = frames[0][0].split("+0x", 1)[0]
        if symbol not in ("[unknown]", "??") and not symbol.startswith("0x"):
            with_symbol += 1
            leaf[symbol, command] += 1
        symbols = {symbol.split("+0x", 1)[0] for symbol, dso in frames if Path(dso).name == binary.name}
        inclusive.update(name for name in symbols if name not in ("[unknown]", "??") and not name.startswith("0x"))
    if not with_symbol:
        raise RuntimeError("No FFmpeg leaf symbols resolved from sampled stacks")
    for (symbol, command), count in leaf.most_common():
        rows.append({"symbol": symbol, "thread": command, "leaf_samples": count,
                     "ffmpeg_leaf_share": count / mapped, "includes_symbol_samples": inclusive[symbol]})
    table(folder / "function-hotspots.csv", rows)
    entries = Counter()
    for (name, _), count in leaf.items():
        entries[name] += count
    symbols = command_output(["nm", "--defined-only", "--format=posix", str(binary)])["output"]
    addresses = {line.split()[0]: line.split()[2] for line in symbols.splitlines() if len(line.split()) >= 3}
    top = []
    for name, count in entries.most_common(20):
        addr = addresses.get(name)
        source = command_output(["addr2line", "-e", str(binary), "-f", addr])["output"].strip() if addr else None
        top.append({"symbol": name, "samples": count, "share": count / mapped, "entry_source": source})
    dump(folder / "symbols.json", {"all_samples": total, "ffmpeg_leaf_samples": mapped,
                                   "resolved_ffmpeg_leaves": with_symbol, "thread_counts": threads, "top": top})
    stacks, _ = collapsed(path)
    fig, ax = plt.subplots(figsize=(10.7, 3.15), layout="constrained")
    draw(ax, stacks, f"W2 Data-Juicer {mode} · optimized unstripped FFmpeg + x264")
    fig.savefig(folder / "symbolized-flame.png", dpi=200, facecolor="white")
    plt.close(fig)


def absolute_work(folder, data, binary):
    from verify import read_jsonl
    import json

    proc = subprocess.run(["perf","script","-G","-F","period,ip,sym,dso","-i",str(data)],
                          capture_output=True,text=True,check=True)
    with gzip.open(folder/"leaf-periods.txt.gz","wt") as out:
        out.write(proc.stdout)
    totals, counts = Counter(), Counter()
    pattern = re.compile(r"^\s*(\d+)\s+[0-9a-fA-F]+\s+(.+?)\s+\(([^)]+)\)\s*$")
    for line in proc.stdout.splitlines():
        match = pattern.match(line)
        if match and Path(match[3]).name == binary.name:
            symbol = match[2].split("+0x")[0]
            totals[symbol] += int(match[1])
            counts[symbol] += 1
    flat_binary_lines = sum(line.rstrip().endswith("/" + binary.name + ")") for line in proc.stdout.splitlines())
    if not counts or sum(counts.values()) != flat_binary_lines:
        raise ValueError("Unable to account for every sampled FFmpeg instruction pointer")
    table(folder/"absolute-hotspots.csv", [dict(symbol=s, samples=counts[s], sampled_cpu_s=ns/1e9)
                                          for s,ns in totals.most_common()])
    jobs=read_jsonl(folder/"jobs.jsonl")
    run=json.loads((folder/"run.json").read_text())
    dump(folder/"absolute-work.json",dict(jobs=len(jobs), outputs=run["samples_out"],
         ffmpeg_user_s=sum(j["child_usage"]["utime"] for j in jobs),
         ffmpeg_system_s=sum(j["child_usage"]["stime"] for j in jobs),
         tree_cpu_s=sum(run[k][f] for k in ("self_usage","child_usage") for f in ("utime","stime")),
         direct_binary_ip_samples=flat_binary_lines,
         binary_leaves_in_stack_view=json.loads((folder/"symbols.json").read_text())["ffmpeg_leaf_samples"],
         sampled_binary_leaf_s=sum(totals.values())/1e9))


def profile(folder, binary, mode="base"):
    folder.mkdir(parents=True)
    scratch = host_and_scratch(folder, "profile")
    binary = binary.resolve(strict=True)
    cpus = cpu_budget(8)
    original = ffmpeg()
    manifest = build("W2", 6)
    shutil.copy2(manifest, folder / "input.json")
    rule = FILTERS["W2"]
    _, baseline = trial(folder / "stock-correctness-control", scratch, manifest, cpus,
                        Variant("stock", "pipe-contiguous"), "stock", rule)
    target = scratch / "symbol-output"
    data = scratch / "perf.data"
    command = ["taskset", "-c", ",".join(map(str, cpus)), "perf", "record", "-F", "143", "-e", "cpu-clock:u",
               "--call-graph", "dwarf,4096", "-o", str(data), "--", sys.executable, str(Path(__file__).resolve()),
               str(folder), str(binary), "--mode", mode, "--worker", str(manifest), str(target), *map(str, cpus)]
    dump(folder / "command.json", command)
    inherit(command, folder / "perf-record.log")
    with gzip.open(folder / "stacks.txt.gz", "wb") as output:
        source = subprocess.Popen(["perf", "script", "-i", str(data)], stdout=subprocess.PIPE)
        with source.stdout:
            shutil.copyfileobj(source.stdout, output)
        if source.wait():
            raise RuntimeError("perf script could not decode the sampled stacks")
    inherit(["perf", "report", "--stdio", "--no-children", "-i", str(data), "--sort", "dso,symbol",
             "--percent-limit", "0.15"], folder / "perf-report.txt")
    compress(data, folder / "perf.data.gz")
    binary_info = command_output(["readelf", "-SW", str(binary)])
    sections = [line.strip() for line in binary_info["output"].splitlines()
                if any(section in line for section in (".debug_info", ".debug_line", ".symtab"))]
    x264_archive = binary.parent.parent / "prefix" / "lib" / "libx264.a"
    x264_info = command_output(["readelf", "-SW", str(x264_archive)])["output"]
    assert any(".debug_info" in row for row in sections) and ".debug_info" in x264_info
    dump(folder / "build.json", {"ffmpeg_stock": original, "ffmpeg_binary": str(binary), "ffmpeg_sha256": sha256(binary),
                                 "ffmpeg": command_output([str(binary), "-version"]), "sections": sections,
                                 "x264_sha256": sha256(x264_archive), "x264_debug_info": True})
    for name in ("x264-build.log", "ffmpeg-build.log"):
        compress(binary.parent.parent / name, folder / (name + ".gz"))
    for name in ("timeline.json", "run.json", "jobs.jsonl", "output.jsonl"):
        shutil.copy2(target / name, folder / name)
    expected, count = validate(manifest, baseline / "output.jsonl", Predicate(*rule))
    actual, actual_count = validate(manifest, target / "output.jsonl", Predicate(*rule))
    if expected != actual or count != actual_count:
        raise RuntimeError("The optimized debug build changed the selected decoded outputs")
    dump(folder / "correctness.json", {"rows": len(expected), "media": count, "matches_stock": True, "signatures": actual})
    symbol_report(folder, binary, mode)
    absolute_work(folder, data, binary)
    shutil.rmtree(scratch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--worker", nargs="+")
    parser.add_argument("--mode", choices=("base","FTQ"), default="base")
    args = parser.parse_args()
    if args.worker:
        manifest = Path(args.worker[0])
        output = Path(args.worker[1])
        cpus = list(map(int, args.worker[2:]))
        os.environ["DJ_FFMPEG"] = str(args.binary)
        early = args.mode == "FTQ"
        slots = JOINT if early else TUNED
        opts = namespace(manifest, output, cpus, *slots, None, predicate=FILTERS["W2"], pushdown=early)
        child(opts, Variant(args.mode, "pipe-fifo" if early else "pipe-contiguous", slots, early), args.evidence / "pipeline.log")
    else:
        profile(args.evidence.resolve(), args.binary, args.mode)
