"""Per-reader QSA and PLE histories and batch-wide QSA writes."""

from dataclasses import dataclass

import torch
from minisgl.core import Batch
from minisgl.shared_cache import CacheBlock, CacheView


@dataclass
class QSASegment:
    """One block's local RoPE frame within the reader's logical token order."""

    # The indexer and FA3 input builder use [start, stop) to locate this block in QSAView.slots.
    start: int
    stop: int
    query_positions: torch.Tensor  # Indexer and attention rotate Q relative to this block.


@dataclass
class QSAView:
    rows: slice  # This reader's queries in the packed batch.
    slots: torch.Tensor  # Indexer and attention map logical positions to physical KV slots.
    segments: list[QSASegment]  # One RoPE frame per nonempty block occurrence.


@dataclass
class PLEView:
    rows: slice  # New tokens for n-grams and convolution.
    history_slots: torch.Tensor  # Visible history tail excluding the reader's own new tokens.


@dataclass
class QSAMetadata:
    views: list[QSAView]  # One per reader, shared by the indexer and attention.
    write_slots: torch.Tensor  # Destinations for K, V and raw index keys in packed row order.
    write_positions: torch.Tensor  # Block-local mRoPE positions for rotating K.
    index_write_windows: torch.Tensor  # QSAPool gathers raw keys by these [window, token] slots.


def _index_write_windows(blocks: list[torch.Tensor], write_slots: torch.Tensor, ratio: int) -> torch.Tensor:
    # Unfold before concatenating so no cached window spans two writers.
    parts = [slots.unfold(0, ratio, 1) for slots in blocks if len(slots) >= ratio]
    return torch.cat(parts) if parts else write_slots.new_empty((0, ratio))


def build_serving_views(
    batch: Batch,
    page_table: torch.Tensor,
    write_slots: torch.Tensor,
    write_positions: torch.Tensor,
    ratio: int,
    history_len: int,
) -> tuple[QSAMetadata, list[PLEView]]:
    views, ple_views, write_blocks = [], [], []
    start = 0
    for req in batch.reqs:
        rows = slice(start, start + req.extend_len)
        slots = page_table[req.table_idx, :req.device_len].long()
        segment = QSASegment(0, len(slots), write_positions[rows])
        views.append(QSAView(rows, slots, [segment]))
        ple_views.append(PLEView(rows, slots[max(0, req.cached_len - history_len):req.cached_len]))
        write_blocks.append(slots[max(0, req.cached_len - ratio + 1):])
        start = rows.stop
    windows = _index_write_windows(write_blocks, write_slots, ratio)
    return QSAMetadata(views, write_slots, write_positions, windows), ple_views


def build_shared_views(
    batch: Batch,
    chains: list[CacheView],
    writers: list[CacheBlock],
    write_slots: torch.Tensor,
    write_positions: torch.Tensor,
    ratio: int,
    history_len: int,
) -> tuple[QSAMetadata, list[PLEView]]:
    sizes = [req.extend_len for req in batch.reqs] if batch.is_prefill else [1] * len(writers)
    writes = dict(zip(writers, write_slots.split(sizes), strict=True))

    # Expand shared pages once per batch, including writers outside the read chains.
    blocks = {block for chain in chains for block in chain}
    blocks.update(writers)
    block_slots = {block: block.token_slots_tensor().long() for block in blocks}

    views, ple_views, write_blocks = [], [], []
    start = 0
    for chain, writer, size in zip(chains, writers, sizes, strict=True):
        rows = slice(start, start + size)
        slots, segments = _shared_segments(
            chain, writer, block_slots, writes, write_positions[rows], batch.is_prefill
        )
        views.append(QSAView(rows, slots, segments))
        history = _ple_history_slots(chain, writer, block_slots, writes, history_len)
        ple_views.append(PLEView(rows, history))
        # A writer can be outside the read chain. Only its own tail continues the window.
        prior = block_slots[writer]
        tail = prior[max(0, len(prior) - ratio + 1):]
        new = writes[writer]
        write_blocks.append(torch.cat((tail, new)) if len(tail) else new)
        start = rows.stop
    windows = _index_write_windows(write_blocks, write_slots, ratio)
    return QSAMetadata(views, write_slots, write_positions, windows), ple_views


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
