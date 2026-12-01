"""
Queue-based scheduling core for async cache requests

``AsyncCacheEngine`` owns two request queues and drains them one forward per
``tick()``:

* ``PrefillRequest`` — fill a ``CacheBlock`` with tokens (optionally attending
  to a context view); resolves with the last-token logits.  All pending
  prefill requests that do not depend on each other's new KV are batched into
  a single forward.
* ``DecodeRequest`` — one decode step for one ``AsyncContext``; all pending
  decode requests are batched into a single ``WorkerGroup`` forward and each
  resolves with its sampled token id.

A ``forward`` request from the asyncio frontend is routed by workload: a
single text token with a cache view joins the decode batch; other requests
with ``input_ids`` (plain prefill, multi-token, or multimodal) join the prefill
batch.  A request without ``input_ids`` is also decode-like and consumes the
pending token from its ``AsyncContext``.

The engine is deliberately synchronous: ``tick()`` blocks on the GPU forward
and resolves plain future objects.  The asyncio frontend (``AsyncLLM``,
Phase 2) drives ``tick()`` from an event-loop task and swaps
``future_factory`` for ``asyncio`` futures — same single thread, so plain
``set_result`` is safe.

Token selection is engine-side: per-request ``forbid_ids`` are masked out of
the logits (a logit bias), then the engine's ``Sampler`` picks the token.
Logits are returned only on request (``return_logits=True``): a prefill then
resolves with the last-token logits (e.g. for the mode-switching probe), a
decode with ``(token_id, raw_logits)``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Deque, List, Optional, Sequence

import torch
from minisgl.core import SamplingParams
from minisgl.shared_cache import (
    AsyncContext,
    CacheBlock,
    CacheView,
    PrefillJob,
    SharedCacheSession,
    WorkerGroup,
)

if TYPE_CHECKING:
    from minisgl.engine import Engine
    from minisgl.engine.sample import Sampler

_GREEDY = SamplingParams(temperature=0.0, max_tokens=1)


class SimpleFuture:
    """Minimal future with the same surface the engine needs from
    ``asyncio.Future`` (``set_result`` / ``set_exception`` / ``done``)."""

    __slots__ = ("_result", "_exception", "_done")

    def __init__(self) -> None:
        self._result: Any = None
        self._exception: Optional[BaseException] = None
        self._done = False

    def set_result(self, result: Any) -> None:
        assert not self._done, "future already resolved"
        self._result = result
        self._done = True

    def set_exception(self, exception: BaseException) -> None:
        assert not self._done, "future already resolved"
        self._exception = exception
        self._done = True

    def done(self) -> bool:
        return self._done

    def exception(self) -> Optional[BaseException]:
        assert self._done, "future not resolved yet"
        return self._exception

    def result(self) -> Any:
        assert self._done, "future not resolved yet"
        if self._exception is not None:
            raise self._exception
        return self._result


@dataclass
class PrefillRequest:
    input_ids: torch.Tensor  # 1-D int32 cpu
    context: CacheView  # may be empty
    write_to: CacheBlock  # block to fill
    return_logits: bool  # resolve with last-token logits instead of None
    future: Any  # resolved with logits [vocab] if return_logits else None
    # Multimodal inputs produced by huggingface.transformers.Processor
    pixel_values: Optional[torch.Tensor] = None
    image_grid_thw: Optional[torch.Tensor] = None
    mm_token_type_ids: Optional[torch.tensor] = None
    fp8_wide_prefill: bool = False


@dataclass
class DecodeRequest:
    context: AsyncContext
    input_id: int  # token to feed (KV not yet stored; typically last sampled)
    forbid_ids: Sequence[int]
    sampling_params: SamplingParams
    return_logits: bool  # also return the raw (pre-mask) logits row
    future: Any  # resolved with token id, or (token id, logits) if return_logits
    sample_token: bool = True


class AsyncCacheEngine:
    """
    Drains async-cache request queues, one forward per ``tick()``.

    Scheduling policy: prefills first, then decodes — each phase batched.  A
    prefill tick runs every pending prefill request that can share a forward
    (see ``_take_prefill_group``) in one batch; a decode tick batches every
    pending decode request into a single ``WorkerGroup`` step.  Prefill and
    decode are still scheduled as separate forwards; mixing them in one is a
    later tick-policy upgrade.
    """

    def __init__(
        self,
        engine: "Engine | None" = None,
        *,
        session: "SharedCacheSession | None" = None,
        sampler: "Sampler | None" = None,
    ):
        if session is None:
            assert engine is not None, "AsyncCacheEngine needs an engine or a session"
            session = SharedCacheSession(engine)
        self.session = session
        if sampler is None:
            assert engine is not None, "AsyncCacheEngine needs an engine or a sampler"
            sampler = engine.sampler
        self.sampler = sampler
        self.statistics = dict(prefill_requests=0, prefill_input_tokens=0,
                               decode_rows=0, raw_forward_rows=0, sampler_rows=0)
        # Swapped for asyncio's loop.create_future by the asyncio frontend.
        self.future_factory: Callable[[], Any] = SimpleFuture
        self._prefill_queue: Deque[PrefillRequest] = deque()
        self._decode_queue: Deque[DecodeRequest] = deque()

    # ------------------------------------------------------------------
    # Block lifecycle
    # ------------------------------------------------------------------

    def create_block(self) -> CacheBlock:
        return self.session.create_block()

    def free_block(self, block: CacheBlock) -> None:
        if self._block_in_use(block):
            raise RuntimeError(f"cannot free {block!r}: referenced by a queued request")
        self.session.free_block(block)

    def merge_blocks(self, left: CacheBlock, right: CacheBlock) -> CacheBlock:
        return self.session.merge_blocks(left, right)

    def append_block(self, left: CacheBlock, right: CacheBlock) -> CacheBlock:
        return self.session.append_block(left, right)

    def _block_in_use(self, block: CacheBlock) -> bool:
        for pf in self._prefill_queue:
            if block is pf.write_to or any(block is b for b in pf.context):
                return True
        for dec in self._decode_queue:
            if block is dec.context.output_block or any(block is b for b in dec.context.cache_view):
                return True
        return False

    # ------------------------------------------------------------------
    # Request submission
    # ------------------------------------------------------------------

    def submit_prefill(
        self,
        token_ids: torch.Tensor,
        *,
        write_to: CacheBlock,
        cache_view: Optional[CacheView] = None,
        return_logits: bool = False,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        fp8_wide_prefill: bool = False,
    ) -> Any:
        """
        Queue a prefill of *into*; returns a future resolved with the last-token
        logits ``[vocab]`` if *return_logits* else None.  Pass ``pixel_values`` /
        ``image_grid_thw`` for a multimodal (image) block.
        """
        future = self.future_factory()
        self._prefill_queue.append(
            PrefillRequest(
                input_ids=token_ids,
                context=list(cache_view or []),
                write_to=write_to,
                return_logits=return_logits,
                future=future,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                fp8_wide_prefill=fp8_wide_prefill,
            )
        )
        return future

    def submit_decode(
        self,
        context: AsyncContext,
        input_id: int,
        *,
        forbid_ids: Sequence[int] = (),
        sampling_params: Optional[SamplingParams] = None,
        return_logits: bool = False,
        sample_token: bool = True,
    ) -> Any:
        """Queue one decode step for *context*; returns a future resolved with
        the sampled token id — or ``(token_id, logits)`` if *return_logits*,
        where *logits* is the raw ``[vocab]`` row before forbid masking.
        ``sample_token=False`` runs the same forward but skips token selection:
        the token result is None. It is used by the raw-logits forward API."""
        if not sample_token and (forbid_ids or sampling_params is not None):
            raise ValueError('Raw forward cannot apply sampling parameters or forbid ids')
        future = self.future_factory()
        self._decode_queue.append(
            DecodeRequest(
                context=context,
                input_id=int(input_id),
                forbid_ids=list(forbid_ids),
                sampling_params=sampling_params or _GREEDY,
                return_logits=return_logits,
                future=future,
                sample_token=sample_token,
            )
        )
        return future

    @property
    def has_work(self) -> bool:
        return bool(self._prefill_queue or self._decode_queue)

    # ------------------------------------------------------------------
    # Tick
    # ------------------------------------------------------------------

    def tick(self) -> Optional[str]:
        """Run at most one forward; returns ``"prefill"``/``"decode"`` or
        ``None`` when both queues are empty."""
        if self._prefill_queue:
            self._run_prefill_batch()
            return "prefill"
        if self._decode_queue:
            self._run_decode_batch()
            return "decode"
        return None

    def _take_prefill_group(self) -> List[PrefillRequest]:
        """Pop the longest prefix of the prefill queue that can share one forward.

        Requests are taken in submission order and stop at the first one that
        would have to see KV this same batch writes — a second write to a block
        already written here, or a context/write block that collides with one.
        Whatever is left keeps its place at the head of the queue for the next
        tick, so the order in which prefills are applied never changes.
        """
        group: List[PrefillRequest] = []
        write_ids: set = set()
        context_ids: set = set()
        while self._prefill_queue:
            req = self._prefill_queue[0]
            write_id = id(req.write_to)
            ctx_ids = {id(b) for b in req.context}
            if group and (
                req.fp8_wide_prefill != group[0].fp8_wide_prefill
                or write_id in write_ids  # two prefills appending to one block
                or write_id in context_ids  # an earlier request reads this block
                or ctx_ids & write_ids  # this request reads a block written here
            ):
                break
            self._prefill_queue.popleft()
            group.append(req)
            write_ids.add(write_id)
            context_ids |= ctx_ids
        return group

    def _run_prefill_batch(self) -> None:
        reqs = self._take_prefill_group()
        jobs = [
            PrefillJob(
                block=req.write_to,
                input_ids=req.input_ids,
                context=list(req.context),
                pixel_values=req.pixel_values,
                image_grid_thw=req.image_grid_thw,
                mm_token_type_ids=req.mm_token_type_ids,
            )
            for req in reqs
        ]
        try:
            if reqs[0].fp8_wide_prefill:
                from minisgl.kernel.fp8 import wide_prefill_tile

                scope = wide_prefill_tile.set(True)
                try:
                    logits = self.session.prefill_batch(jobs)
                finally:
                    wide_prefill_tile.reset(scope)
            else:
                logits = self.session.prefill_batch(jobs)
        except Exception as exc:
            for req in reqs:
                if not req.future.done():
                    req.future.set_exception(exc)
            raise
        # Clone outside inference mode: callers own the returned row and may
        # mutate it (e.g. a forbid mask before their own argmax).
        self.statistics['prefill_requests'] += len(reqs)
        self.statistics['prefill_input_tokens'] += sum(req.input_ids.numel() for req in reqs)
        for req, rows in zip(reqs, logits):
            req.future.set_result(rows[0].clone() if req.return_logits else None)

    def _run_decode_batch(self) -> None:
        # Take everything queued; reject late duplicates of an output block
        # (one agent, two concurrent steps — a user error) without failing the
        # whole tick.
        reqs: List[DecodeRequest] = []
        seen_outputs = set()
        while self._decode_queue:
            req = self._decode_queue.popleft()
            out_id = id(req.context.output_block)
            if out_id in seen_outputs:
                req.future.set_exception(
                    ValueError("two decode requests write the same block in one step")
                )
                continue
            seen_outputs.add(out_id)
            reqs.append(req)
        if not reqs:
            return

        try:
            # Build the group/inputs INSIDE the try too: anything that raises here
            # (e.g. a bad cache view) must fail the popped futures, otherwise the
            # awaiting coroutines hang forever instead of seeing the error.
            group = WorkerGroup([req.context for req in reqs])
            input_ids = torch.tensor([req.input_id for req in reqs], dtype=torch.int32)
            logits = self.session.decode_step(group, input_ids)  # inference_mode inside
            self.statistics['decode_rows'] += len(reqs)
            self.statistics['raw_forward_rows'] += sum(not req.sample_token for req in reqs)
            # Snapshot raw rows before the forbid mask mutates them.  Cloned
            # outside inference mode: callers own these rows and may mutate
            # them (e.g. a forbid mask before their own argmax).
            raw_logits = {i: logits[i].clone() for i, req in enumerate(reqs) if req.return_logits}
            with torch.inference_mode():
                sampled = [i for i, req in enumerate(reqs) if req.sample_token]
                # Preserve the original row order and RNG consumption when a
                # stochastic consumer shares a tick with raw-forward requests.
                stochastic = any(not req.sampling_params.is_greedy for req in reqs)
                if len(sampled) == len(reqs) or stochastic:
                    next_tokens = dict(enumerate(self._select_tokens(logits, reqs).tolist()))
                elif sampled:
                    selected = self._select_tokens(logits[sampled], [reqs[i] for i in sampled])
                    next_tokens = dict(zip(sampled, selected.tolist()))
                else:
                    next_tokens = {}
        except Exception as exc:
            for req in reqs:
                if not req.future.done():
                    req.future.set_exception(exc)
            raise
        for i, req in enumerate(reqs):
            token = int(next_tokens[i]) if req.sample_token else None
            req.future.set_result((token, raw_logits[i]) if req.return_logits else token)

    def _select_tokens(self, logits: torch.Tensor, reqs: List[DecodeRequest]) -> torch.Tensor:
        self.statistics['sampler_rows'] += len(reqs)
        for i, req in enumerate(reqs):
            if req.forbid_ids:
                idx = torch.tensor(req.forbid_ids, dtype=torch.int64, device=logits.device)
                logits[i, idx] = float("-inf")
        args = self.sampler.prepare_params([req.sampling_params for req in reqs])
        return self.sampler.sample(logits, args).cpu()
