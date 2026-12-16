"""Hybrid concurrency helpers: asyncio.TaskGroup for I/O and ProcessPoolExecutor for CPU."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.core.protocols import TelemetryStore
from waferguard.domain.descriptors import CohortStats, Suspect


async def investigate_cohorts(
    store: TelemetryStore,
    suspects: list[Suspect],
    window: timedelta = timedelta(hours=4),
) -> list[CohortStats]:
    """Run cohort telemetry lookups concurrently for all suspect chambers."""
    tasks: list[asyncio.Task[CohortStats]] = []
    async with asyncio.TaskGroup() as tg:
        for suspect in suspects:
            tasks.append(tg.create_task(store.cohort(suspect.chamber_id, suspect.ts, window)))
    return [task.result() for task in tasks]


def _extract_span(
    memmap_path: str,
    span: tuple[int, int],
    extractor_fn: Callable[[np.ndarray], pd.DataFrame],
) -> pd.DataFrame:
    """Open memmap read-only inside worker process and extract features for [start:end]."""
    start, end = span
    mm = np.lib.format.open_memmap(memmap_path, mode="r")
    chunk = np.asarray(mm[start:end], dtype=np.uint8)
    df = extractor_fn(chunk)
    df["row"] = np.arange(start, end, dtype=np.int32)
    return df


def extract_memmap_parallel(
    memmap_path: Path,
    n_rows: int,
    extractor_fn: Callable[[np.ndarray], pd.DataFrame],
    chunk: int = 4096,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Extract features across a memmap using a ProcessPoolExecutor without array pickling."""
    if n_rows <= 0:
        return extractor_fn(np.empty((0, 3, 64, 64), dtype=np.uint8))

    spans = [(i, min(i + chunk, n_rows)) for i in range(0, n_rows, chunk)]
    workers = max_workers or min(os.cpu_count() or 1, len(spans))
    worker_fn = partial(_extract_span, str(memmap_path), extractor_fn=extractor_fn)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(worker_fn, spans))
    return pd.concat(parts, ignore_index=True)


async def run_in_process_pool(
    pool: ProcessPoolExecutor,
    fn: Callable[..., pd.DataFrame],
    *args: object,
) -> pd.DataFrame:
    """Bridge CPU-bound work onto a shared ProcessPoolExecutor from async code."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(pool, partial(fn, *args))
