"""Opt-in wall-clock spans for offline analysis of a live control run."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import re
import sys
import time


current = ContextVar("rover_timing", default=None)


class Timing:
    def __init__(self, started=None):
        self.started = time.perf_counter_ns() if started is None else started
        self.spans = []

    def add(self, phase, started, *, ended=None, **fields):
        ended = time.perf_counter_ns() if ended is None else ended
        self.spans.append(dict(phase=phase, start_ms=round((started-self.started)/1e6, 3),
                               duration_ms=round((ended-started)/1e6, 3), **fields))


@contextmanager
def span(phase):
    trace = current.get()
    if trace is None:
        yield
        return
    started = time.perf_counter_ns()
    try:
        yield
    finally:
        trace.add(phase, started)


def profile_forward(forward):
    """Trace each awaited model forward and identify the caller by file and line."""
    async def invoke(*args, **kwargs):
        trace = current.get()
        if trace is None:
            return await forward(*args, **kwargs)
        caller = sys._getframe(1)
        while caller.f_back is not None and caller.f_code.co_name in ("forward", "observe_forward"):
            caller = caller.f_back
        source = f"{caller.f_code.co_filename.rsplit('/', 1)[-1]}:{caller.f_lineno}"
        del caller
        token_ids = kwargs.get("input_ids", args[0] if args else None)
        rows = token_ids.numel() if hasattr(token_ids, "numel") else len(token_ids) if isinstance(token_ids, (list, tuple)) else 1
        started = time.perf_counter_ns()
        try:
            return await forward(*args, **kwargs)
        finally:
            trace.add("model.forward", started, source=source, rows=int(rows),
                      images=kwargs.get("pixel_values") is not None,
                      stream=asyncio.current_task().get_name())
    return invoke


def _worker_profile(operation, args):
    trace = Timing()
    token = current.set(trace)
    try:
        return operation(*args), trace.spans
    finally:
        current.reset(token)


def worker_result(worker, phase, operation, *args):
    trace = current.get()
    if trace is None:
        return worker.submit(operation, *args).result()
    started = time.perf_counter_ns()
    result, child = worker.submit(_worker_profile, operation, args).result()
    trace.add(phase, started, worker_spans=child)
    return result


def rover_event(agent, phase, **fields):
    if getattr(getattr(agent, "args", None), "profile_timing", False):
        with agent.timing_lock:
            try:
                agent.log("timing", dict(phase=phase, episode_id=agent.output.name,
                                         monotonic_s=time.monotonic(), **fields))
            except (OSError, ValueError):
                # Profiling disk errors and late worker completion do not interrupt control.
                pass


def server_audit(fields):
    episode = fields.get("episode_id")
    line = json.dumps(fields, allow_nan=False, separators=(",", ":"))
    if isinstance(episode, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,120}", episode):
        folder = Path(__file__).resolve().parents[1] / ".runtime/live_rover/timing"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / (episode + ".jsonl")).open("a") as file:
                file.write(line + "\n")
            return
        except OSError:
            pass
    print("TIMING_AUDIT " + line, flush=True)
