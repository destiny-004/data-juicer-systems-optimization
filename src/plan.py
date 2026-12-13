"""Make a media execution plan without changing sample identities or annotations."""

import heapq
from pathlib import Path

from workload import sha256

from fusion_media import TARGET_HEIGHT, TARGET_WIDTH


def identity(path):
    item = path.stat()
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns


def build_jobs(rows, assets, reuse):
    """Index source content within a single recipe run over a stable media snapshot."""
    jobs, references, known_keys = [], [], {}
    snapshot = {}
    for row in rows:
        mapped = []
        for asset_key in row["videos"]:
            asset = assets[asset_key]
            path = Path(asset["path"])
            if path not in snapshot:
                before = identity(path)
                content = sha256(path) if reuse else None
                if identity(path) != before:
                    raise RuntimeError(f"Video changed while planning: {path}")
                if reuse and content != asset["sha256"]:
                    raise RuntimeError(f"Video differs from the input manifest: {path}")
                snapshot[path] = (before, content)
            before, content = snapshot[path]
            if content in known_keys:
                mapped.append(known_keys[content])
                continue
            key = f"video-{len(jobs):05d}"
            cost = asset["frames"] * (asset["width"] * asset["height"] + TARGET_WIDTH * TARGET_HEIGHT)
            cost += 64 * before[2]
            jobs.append({"id": key, "videos": [str(path)], "cost": cost, "identity": list(before)})
            if reuse:
                known_keys[content] = key
            mapped.append(key)
        references.append(mapped)
    return jobs, references


def assign(jobs, workers, balanced):
    """Order the input so that Data-Juicer's contiguous Arrow shards have balanced cost."""
    workers = min(workers, len(jobs))
    if workers < 1:
        raise ValueError("The recipe requires at least one media job")
    quotient, surplus = divmod(len(jobs), workers)
    sizes = [quotient + int(rank < surplus) for rank in range(workers)]
    buckets = [[] for _ in sizes]
    if balanced:
        loads = [(0, rank) for rank in range(workers)]
        heapq.heapify(loads)
        for job in sorted(jobs, key=lambda item: (-item["cost"], item["id"])):
            cost, rank = heapq.heappop(loads)
            buckets[rank].append(job)
            if len(buckets[rank]) < sizes[rank]:
                heapq.heappush(loads, (cost + job["cost"], rank))
    else:
        first = 0
        for rank, size in enumerate(sizes):
            buckets[rank] = jobs[first:first + size]
            first += size
    return [dict(job, shard=rank) for rank, items in enumerate(buckets) for job in items]
