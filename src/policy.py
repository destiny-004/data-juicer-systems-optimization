"""Predicate movement and bounded resource policies for the video recipe."""

import operator
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context

SOURCE_FIELDS = frozenset(("source_frames", "annotation_instances", "annotation_person", "source_selection_flag"))
MAPPER_WRITES = frozenset(("videos", "output_width", "output_height"))
OPERATIONS = {"ge": operator.ge, "le": operator.le, "eq": operator.eq}


@dataclass(frozen=True)
class Predicate:
    field: str
    relation: str
    value: int

    def matches(self, row):
        return OPERATIONS[self.relation](row[self.field], self.value)

    def __post_init__(self):
        if self.relation not in OPERATIONS:
            raise ValueError(f"Unknown comparison {self.relation}")


def legal_order(predicate, request_pushdown, validated_inputs, expose_intermediate=False):
    """Move a pure source predicate across a final-artifact-only, row-preserving mapper."""
    if predicate is None:
        return "none"
    if request_pushdown and validated_inputs and not expose_intermediate:
        if predicate.field in SOURCE_FIELDS and predicate.field not in MAPPER_WRITES:
            return "before"
    return "after"


def ffmpeg_thread_shape(asset, fixed, adaptive):
    if not adaptive:
        return fixed, None
    pixels = asset["width"] * asset["height"]
    if pixels >= 960 * 540:
        return (2, 1, 1), 2
    return (1, 1, 1), 1


class CoreLeasePool:
    """Grant disjoint temporary CPU sets across independently running mapper processes."""

    def __init__(self, cpus):
        context = get_context("fork")
        self.cpus = tuple(cpus)
        self.condition = context.Condition()
        self.free = context.RawArray("b", [1] * len(cpus))

    @contextmanager
    def acquire(self, width):
        width = min(width, len(self.cpus))
        start = time.monotonic()
        with self.condition:
            self.condition.wait_for(lambda: sum(self.free) >= width)
            selected = [index for index, free in enumerate(self.free) if free][:width]
            for index in selected:
                self.free[index] = 0
        cpus = tuple(self.cpus[index] for index in selected)
        previous = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, cpus)
            yield cpus, time.monotonic() - start
        finally:
            try:
                os.sched_setaffinity(0, previous)
            finally:
                with self.condition:
                    for index in selected:
                        self.free[index] = 1
                    self.condition.notify_all()
