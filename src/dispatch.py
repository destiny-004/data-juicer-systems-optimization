"""A common media executor with a switchable per-worker or shared task source."""

import os
import resource
import subprocess
import tempfile
import time
import traceback
from collections import deque
from itertools import groupby
from multiprocessing import get_context
from multiprocessing.connection import wait

from plan import assign
from workload import dump

SWITCH_FIELDS = ("nvcsw", "nivcsw")


def switches(usage):
    return {field: getattr(usage, f"ru_{field}") for field in SWITCH_FIELDS}


def with_wait4(command):
    """Independently observe only the FFmpeg process reaped for this job."""
    with tempfile.TemporaryFile() as errors:
        child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace"))
    return switches(usage)


def worker(own, parent, fn):
    parent.close()
    with own:
        own.send(("ready", os.getpid(), time.monotonic()))
        while True:
            job = own.recv()
            received = time.monotonic()
            if job is None:
                usage = {key: switches(resource.getrusage(scope)) for key, scope in (
                    ("worker", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN),
                )}
                own.send(("stopped", received, usage))
                return
            try:
                result = fn(job)
            except Exception:
                own.send(("failed", traceback.format_exc()))
                return
            own.send(("done", result, received, time.monotonic()))


class PipeDispatcher:
    """Send one job at a time per worker while keeping the transport and worker loop fixed."""

    def __init__(self, policy, workers, trace):
        self.policy = policy
        self.workers = workers
        self.trace = trace

    def __call__(self, jobs, fn):
        count = min(self.workers, len(jobs))
        planned = time.monotonic()
        if self.policy in ("contiguous", "lpt"):
            ordered = assign(jobs, count, self.policy == "lpt")
            sources = [deque(group) for _, group in groupby(ordered, key=lambda row: row["shard"])]
        else:
            ordered = sorted(jobs, key=lambda job: (-job["cost"], job["id"])) if self.policy == "cost" else jobs
            sources = [deque(ordered)] * count
        launching = time.monotonic()
        records = {rank: {"rank": rank} for rank in range(count)}
        assignments = {}
        output = []
        context = get_context("fork")
        children = {}

        def send_job(conn, rank):
            pending = sources[rank]
            if pending:
                job = pending.popleft()
                assignments[job["id"]] = {"id": job["id"], "rank": rank, "parent_sent": time.monotonic()}
                conn.send(job)
            else:
                records[rank]["no_more_work"] = time.monotonic()

        try:
            for rank in range(count):
                parent, child = context.Pipe()
                proc = context.Process(target=worker, args=(child, parent, fn))
                proc.start()
                child.close()
                children[parent] = (rank, proc)
            while len(output) < len(jobs):
                for conn in wait(children):
                    now = time.monotonic()
                    rank, _ = children[conn]
                    kind, *data = conn.recv()
                    if kind == "failed":
                        raise RuntimeError(data[0])
                    if kind == "ready":
                        records[rank].update(pid=data[0], ready=data[1], ready_observed=now)
                    elif kind == "done":
                        result, received, finished = data
                        assignments[result["id"]].update(worker_received=received, worker_replied=finished,
                                                         parent_received=now)
                        output.append(result)
                    else:
                        raise RuntimeError(f"Unexpected worker message {kind}")
                    send_job(conn, rank)
            mapped = time.monotonic()
            for conn, (rank, _) in children.items():
                records[rank]["stop_sent"] = time.monotonic()
                conn.send(None)
            for conn, (rank, proc) in children.items():
                kind, received, usage = conn.recv()
                if kind != "stopped":
                    raise RuntimeError(f"Worker {rank} did not acknowledge shutdown")
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(f"Worker {rank} exited with status {proc.exitcode}")
                records[rank].update(stop_received=received, joined=time.monotonic(), usage=usage)
        finally:
            for conn, (_, proc) in children.items():
                conn.close()
                if proc.is_alive():
                    proc.terminate()
                proc.join()
                proc.close()
        dump(self.trace, {"policy": self.policy, "planning_start": planned, "launch_start": launching,
                          "all_results_received": mapped, "workers": list(records.values()),
                          "messages": list(assignments.values())})
        return output
