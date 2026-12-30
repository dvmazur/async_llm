"""Per-reader QSA histories, batch-wide writes and PLE windows."""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.shared_cache import CacheBlock, CacheView

if TYPE_CHECKING:
    from .qwen4_qsa import FA2Plan


@dataclass
class QSASegment:
    """One block's local RoPE frame within the reader's logical token order."""

    # Logical interval [start, stop) in QSAView.slots.
    start: int
    stop: int
    query_positions: torch.Tensor  # Indexer and attention rotate Q relative to this block.


@dataclass
class QSAView:
    """Logical history of one reader, before packing the attention inputs."""

    slots: torch.Tensor
    segments: list[QSASegment]

    def group_ranges(self, ratio):
        # A complete group belongs to the segment containing its first token.
        # Only the last group in that range can cross a segment boundary.
        start = 0
        for segment in self.segments:
            stop = min((segment.stop + ratio - 1) // ratio, len(self.slots) // ratio)
            yield start, stop, start < stop and stop * ratio > segment.stop
            start = stop

    @property
    def num_queries(self):
        return len(self.segments[0].query_positions)


@dataclass
class QSAWrites:
    slots: torch.Tensor  # Destinations for K, V and raw index keys in packed row order.
    positions: torch.Tensor  # Block-local mRoPE positions for rotating K.
    index_windows: torch.Tensor  # QSAPool gathers raw keys by these [window, token] slots.


@dataclass
class Qwen4CacheMetadata:
    """Logical cache reads and writes before choosing an execution profile."""

    views: list[QSAView]
    writes: QSAWrites
    ple_windows: torch.Tensor


def _host_tensor(values, target):
    return torch.tensor(values, dtype=target.dtype, device="cpu", pin_memory=target.is_cuda)


@dataclass
class QSAMetadata:
    """Packed tensors shared by the indexer and attention across all QSA layers."""

    writes: QSAWrites
    ple_windows: torch.Tensor
    rows: slice  # Query range in the packed batch, also used to offset GEMM jobs.
    slots: torch.Tensor  # [readers, capacity], logical positions -> physical KV slots.
    query_edges: torch.Tensor  # [queries, segments + 1], causal bounds for FA3 and the indexer.
    query_positions: torch.Tensor  # [queries, segments, 3], local mRoPE coordinates.
    query_to_worker: torch.Tensor  # [queries], row of slots for each query.

    # Dense attention has no GEMM jobs. Each segment join can split at most one group.
    jobs: torch.Tensor  # reader, segment, first query, query count, first group, group count
    crossing_slots: torch.Tensor
    crossing_rows: torch.Tensor
    # Shared by all layers. A short final tile needs its own plan.
    fa2_plans: dict[int, "FA2Plan"] = field(default_factory=dict, repr=False)

    @classmethod
    def allocate(cls, slots, writes, ple_windows, depth, config):
        queries = len(writes.slots)
        ratio = config.indexer_compress_ratio
        sparse = slots.size(1) // ratio > config.indexer_budget // ratio
        jobs = len(slots) * depth if sparse else 0
        crossings = len(slots) * (depth - 1) if sparse else 0
        return cls(
            rows=slice(0, queries),
            writes=writes,
            ple_windows=ple_windows,
            slots=slots,
            query_edges=slots.new_empty((queries, depth + 1), dtype=torch.long),
            query_positions=slots.new_zeros((queries, depth, 3), dtype=torch.long),
            jobs=slots.new_zeros((jobs, 6), dtype=torch.int32),
            crossing_slots=slots.new_zeros((crossings, ratio), dtype=torch.long),
            crossing_rows=slots.new_zeros(crossings, dtype=torch.long),
            query_to_worker=slots.new_empty(queries, dtype=torch.int32),
        )

    @classmethod
    def pack(cls, cache: Qwen4CacheMetadata, config):
        views = cache.views
        # Eager borrows a single history. Multiple readers share one rectangular table.
        slots = views[0].slots[None] if len(views) == 1 else torch.nn.utils.rnn.pad_sequence(
            [v.slots for v in views], batch_first=True
        )
        depth = max(len(v.segments) for v in views)
        metadata = cls.allocate(slots, cache.writes, cache.ple_windows, depth, config)
        metadata.fill(views)
        return metadata

    def tiles(self):
        """Bound prefill scores and rotations. All tiles share histories and indexer jobs."""
        if len(self.query_edges) <= 256:
            yield self
            return
        for start in range(0, len(self.query_edges), 256):
            rows = slice(start, min(start + 256, len(self.query_edges)))
            yield replace(
                self, rows=rows, query_edges=self.query_edges[rows],
                query_positions=self.query_positions[rows], query_to_worker=self.query_to_worker[rows],
            )

    def fill(self, views: list[QSAView]) -> None:
        """Slots are already bound. Pack RoPE frames, causal bounds and sparse jobs in query order."""
        depth = self.query_positions.size(1)
        rows = len(self.query_edges)
        single = rows == len(views)
        bounds, readers = [], []
        if len(self.jobs):
            jobs, crossings = [], []
            ratio = self.crossing_slots.size(1)
            groups = self.slots.size(1) // ratio
        first = 0
        for i, view in enumerate(views):
            stop = first + view.num_queries
            positions = [s.query_positions for s in view.segments]
            torch.stack(positions, dim=1, out=self.query_positions[first:stop, :len(positions)])
            # For prefill, prepend the offset from packed row q to its visible length:
            # the last row (stop - 1) sees end tokens, so row q sees end - stop + q + 1.
            end = len(view.slots)
            edges = [s.start for s in view.segments] + [end] * (depth + 1 - len(view.segments))
            bounds.append(edges if single else [end - stop, *edges])
            readers.extend([i] * view.num_queries)
            if len(self.jobs):
                for j, (lo, hi, crosses) in enumerate(view.group_ranges(ratio)):
                    if hi > lo:
                        jobs.append((i, j, first, view.num_queries, lo, hi - lo))
                    if crosses:
                        self.crossing_slots[len(crossings)].copy_(view.slots[(hi-1)*ratio:hi*ratio])
                        crossings.append(i * groups + hi - 1)
            first = stop

        if first < rows:
            # One dummy reader for all padded queries, with a single visible token.
            bounds.append([0, 0] + [1] * depth)
            readers.extend([len(views)] * (rows - first))
        self.query_to_worker.copy_(_host_tensor(readers, self.query_to_worker), non_blocking=True)
        limits = _host_tensor(bounds, self.query_edges)
        if single:
            self.query_edges.copy_(limits, non_blocking=True)
        else:
            limits = limits.to(self.slots.device, non_blocking=True)
            limits = limits.index_select(0, self.query_to_worker)
            visible = limits[:, :1] + torch.arange(1, rows + 1, device=self.slots.device)[:, None]
            torch.minimum(limits[:, 1:], visible, out=self.query_edges)
        if len(self.jobs):
            jobs.extend([(0,) * 6] * (len(self.jobs) - len(jobs)))
            # Redirect unused crossings to distinct scratch rows outside the live keys.
            size = len(self.slots) * groups
            crossings.extend(range(size, size + len(self.crossing_rows) - len(crossings)))
            for target, values in ((self.jobs, jobs), (self.crossing_rows, crossings)):
                target.copy_(_host_tensor(values, target), non_blocking=True)


def _ple_windows(history, writes, history_len):
    """One causal window per new token. Missing slots are EOS for hashing and zero for convolution."""
    slots = torch.cat((history, writes))
    if len(history) < history_len:
        slots = torch.nn.functional.pad(slots, (history_len - len(history), 0), value=-1)
    return slots.unfold(0, history_len + 1, 1)


def _index_write_windows(blocks: list[torch.Tensor], write_slots: torch.Tensor, ratio: int) -> torch.Tensor:
    # Unfold before concatenating so no cached window spans two writers.
    parts = [slots.unfold(0, ratio, 1) for slots in blocks if len(slots) >= ratio]
    return torch.cat(parts) if parts else write_slots.new_empty((0, ratio))


def prepare_cache(batch, mrope_positions, config, history_len):
    ctx = get_global_ctx()
    slots = batch.out_loc.long()
    positions = batch.positions[:, None].expand(-1, 3) if mrope_positions is None else mrope_positions.T
    ctx.kv_cache.token_ids.index_copy_(0, slots, batch.input_ids.int())
    ctx.kv_cache.rope_positions.index_copy_(0, slots, positions.int())
    ratio = config.indexer_compress_ratio
    shared = ctx.gdn_ar
    if shared is None:
        return build_serving_views(batch, ctx.page_table, slots, positions, ratio, history_len)
    return build_shared_views(
        batch, shared.cache_structure, shared.write_to, slots, positions, ratio, history_len
    )


def build_serving_views(
    batch: Batch,
    page_table: torch.Tensor,
    write_slots: torch.Tensor,
    write_positions: torch.Tensor,
    ratio: int,
    history_len: int,
) -> Qwen4CacheMetadata:
    views, write_blocks = [], []
    ple_windows = write_slots.new_empty((len(write_slots), history_len + 1))
    start = 0
    for req in batch.reqs:
        rows = slice(start, start + req.extend_len)
        slots = page_table[req.table_idx, :req.device_len].long()
        segment = QSASegment(0, len(slots), write_positions[rows])
        views.append(QSAView(slots, [segment]))
        history = slots[max(0, req.cached_len - history_len):req.cached_len]
        ple_windows[rows] = _ple_windows(history, write_slots[rows], history_len)
        write_blocks.append(slots[max(0, req.cached_len - ratio + 1):])
        start = rows.stop
    windows = _index_write_windows(write_blocks, write_slots, ratio)
    return Qwen4CacheMetadata(views, QSAWrites(write_slots, write_positions, windows), ple_windows)


def build_shared_views(
    batch: Batch,
    chains: list[CacheView],
    writers: list[CacheBlock],
    write_slots: torch.Tensor,
    write_positions: torch.Tensor,
    ratio: int,
    history_len: int,
) -> Qwen4CacheMetadata:
    sizes = [req.extend_len for req in batch.reqs] if batch.is_prefill else [1] * len(writers)
    real_slots = write_slots if batch.is_prefill else write_slots[:len(writers)]
    writes = dict(zip(writers, real_slots.split(sizes), strict=True))

    # Expand shared pages once per batch, including writers outside the read chains.
    blocks = {block for chain in chains for block in chain}
    blocks.update(writers)
    block_slots = {block: block.token_slots_tensor().long() for block in blocks}

    views, write_blocks = [], []
    ple_windows = write_slots.new_empty((len(write_slots), history_len + 1))
    start = 0
    for chain, writer, size in zip(chains, writers, sizes, strict=True):
        rows = slice(start, start + size)
        slots, segments = _shared_segments(
            chain, writer, block_slots, writes, write_positions[rows], batch.is_prefill
        )
        views.append(QSAView(slots, segments))
        history = _ple_history_slots(chain, writer, block_slots, writes, history_len)
        ple_windows[rows] = _ple_windows(history, writes[writer], history_len)
        # A writer can be outside the read chain. Only its own tail continues the window.
        prior = block_slots[writer]
        tail = prior[max(0, len(prior) - ratio + 1):]
        new = writes[writer]
        write_blocks.append(torch.cat((tail, new)) if len(tail) else new)
        start = rows.stop
    windows = _index_write_windows(write_blocks, write_slots, ratio)
    if start < len(write_slots):
        # Each padded QSA query attends only to its own reserved slot.
        for i in range(start, len(write_slots)):
            rows = slice(i, i + 1)
            views.append(QSAView(write_slots[rows], [QSASegment(0, 1, write_positions[rows])]))
        # PLE can process all padding as one independent sequence.
        ple_windows[start:] = _ple_windows(write_slots[:0], write_slots[start:], history_len)
    return Qwen4CacheMetadata(views, QSAWrites(write_slots, write_positions, windows), ple_windows)


def _shared_segments(
    chain: CacheView,
    writer: CacheBlock,
    block_slots: dict[CacheBlock, torch.Tensor],
    writes: dict[CacheBlock, torch.Tensor],
    local_positions: torch.Tensor,
    prefill: bool,
) -> tuple[torch.Tensor, list[QSASegment]]:
    # Prefill appends to the final block. Decode sees every write in the explicit chain.
    if prefill:
        positions = local_positions + sum(block.mrope_span for block in chain[:-1])
    else:
        span = sum(block.mrope_span + int(block in writes) for block in chain)
        positions = torch.full_like(local_positions, max(0, span - 1))

    parts, segments = [], []
    start = offset = 0
    for block in chain:
        prior = block_slots[block]
        parts.append(prior)
        added = 0
        if block in writes:
            parts.append(writes[block])
            added = len(writes[block])
        stop = start + len(prior) + added
        if stop > start:
            segments.append(QSASegment(start, stop, positions - offset))
        offset += block.mrope_span + added
        start = stop

    if writer not in chain:
        # Implicit self contributes only the current token, at relative distance zero.
        new = writes[writer]
        parts.append(new)
        segments.append(QSASegment(start, start + len(new), local_positions))
    return torch.cat(parts), segments


def _ple_history_slots(
    chain: CacheView,
    writer: CacheBlock,
    block_slots: dict[CacheBlock, torch.Tensor],
    writes: dict[CacheBlock, torch.Tensor],
    length: int,
) -> torch.Tensor:
    # A worker's own write can be in the middle of the chain. Keep other workers' new tokens.
    tail = []
    for block in reversed(chain):
        if not length:
            break
        if block is not writer and block in writes:
            tail.append(writes[block][-length:])
            length -= len(tail[-1])
        if length:
            tail.append(block_slots[block][-length:])
            length -= len(tail[-1])
    return torch.cat(tail[::-1]) if tail else writes[writer][:0]
