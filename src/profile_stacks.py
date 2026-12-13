"""Render sampled CPU stacks exported by perf script."""

import gzip
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from workload import dump

SAMPLE = re.compile(r"^\s*(.+?)\s+\d+(?:/\d+)?\s+(?:\[\d+\]\s+)?[\d.]+:\s+.*cpu-clock")
FRAME = re.compile(r"^\s+[0-9a-f]+\s+(.+?)\s+\((.+)\)\s*$")


def sample_stacks(path):
    command = None
    frames = []
    with gzip.open(path, mode="rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            header = SAMPLE.match(line)
            if header:
                if command is not None:
                    yield command, frames
                command, frames = header[1], []
            elif command is not None:
                frame = FRAME.match(line)
                if frame:
                    frames.append((frame[1], Path(frame[2]).name))
    if command is not None:
        yield command, frames


def collapsed(path):
    stacks = Counter()
    processes = Counter()
    threads = Counter()
    missing = 0
    for command, frames in sample_stacks(path):
        names = [obj for _, obj in frames]
        if command.lower().startswith("ffmpeg") or any("ffmpeg" in obj for obj in names):
            process = "FFmpeg"
        elif "python" in command.lower() or any("python" in obj for obj in names):
            process = "Python / Data-Juicer"
        else:
            process = "Other"
        processes[process] += 1
        threads[f"{process} / {command}"] += 1
        if not frames:
            missing += 1
        labels = []
        for symbol, obj in reversed(frames[:6]):
            symbol = symbol.split("+0x", 1)[0]
            if symbol.startswith("0x") or symbol in ("[unknown]", "??"):
                symbol = f"[{obj}]"
            if not labels or labels[-1] != symbol:
                labels.append(symbol)
        stacks[(process, command, *(labels or ["[no user stack]"]))] += 1
    return stacks, {"process_samples": processes, "thread_samples": threads, "stack_missing": missing}


def draw(ax, stacks, title):
    counts = Counter()
    children = {}
    for stack, samples in stacks.items():
        counts[()] += samples
        for depth in range(len(stack)):
            parent, child = stack[:depth], stack[:depth + 1]
            counts[child] += samples
            children.setdefault(parent, set()).add(child)
    total = counts[()]
    colors = ["#2d7595", "#558f9a", "#80a9a8", "#8ca5ba", "#a3b6c4", "#acbfd0", "#bbcad6", "#d1dae1"]

    def branch(parent, x):
        level = len(parent)
        for child in sorted(children.get(parent, ()), key=lambda key: (-counts[key], key)):
            width = counts[child] / total
            if width >= 0.006:
                ax.add_patch(Rectangle((x, level), width, 0.89, facecolor=colors[level],
                                       edgecolor="white", linewidth=0.5))
                capacity = int(width * 145)
                if capacity >= 6:
                    name = child[-1]
                    label = name if len(name) <= capacity else name[:capacity - 1] + "…"
                    ax.text(x + 0.004, level + 0.45, label, va="center", fontsize=7.5,
                            color="white" if level < 2 else "#1e2e38")
                branch(child, x)
            x += width

    branch((), 0)
    ax.set(xlim=(0, 1), ylim=(-0.2, 8), yticks=[])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(f"{title} · {total:,} CPU-clock samples", loc="left", fontsize=11, color="#17374e")
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_profiles(evidence, results):
    profiles = []
    for name in ("base", "ABC"):
        source = evidence / "profile" / name / "stacks.txt.gz"
        if source.is_file():
            stacks, metrics = collapsed(source)
            if stacks:
                profiles.append((name, stacks, metrics))
    if not profiles:
        return
    fig, axes = plt.subplots(len(profiles), figsize=(10, 2.35 * len(profiles)), squeeze=False,
                             layout="constrained")
    for ax, (name, stacks, _) in zip(axes[:, 0], profiles):
        draw(ax, stacks, "Baseline" if name == "base" else "A+B+C")
    fig.savefig(results / "cpu-flame.png", dpi=190, facecolor="white")
    plt.close(fig)
    dump(results / "profile-samples.json", {name: metrics for name, _, metrics in profiles})
