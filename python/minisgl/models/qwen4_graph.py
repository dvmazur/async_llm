"""Replay all Qwen4 decoder layers with static QSA and PLE inputs."""

from dataclasses import dataclass

import torch

from minisgl.attention import BaseAttnMetadata
from minisgl.shared_cache.graph import SharedGraphIO

from .qwen4_views import QSAMetadata, QSAWrites, Qwen4CacheMetadata, prepare_cache


def _dense_limit(cfg):
    # The incomplete last group is always visible outside the top-k budget.
    ratio = cfg.indexer_compress_ratio
    return (cfg.indexer_budget // ratio + 1) * ratio - 1


@dataclass(frozen=True, kw_only=True)
class QSAGraphShape:
    """Static dimensions shared by QSA buffers for one graph."""

    rows: int
    readers: int
    depth: int
    capacity: int

    @classmethod
    def prefill(cls, rows, capacity, *, depth, max_graph_bs):
        # A single extra reader backs every padded query, even when all workers are active.
        return cls(rows=rows, readers=min(rows, max_graph_bs) + 1,
                   depth=depth, capacity=capacity)

    @classmethod
    def decode(cls, rows, capacity, *, depth):
        # The writer may be outside the chain and contribute one implicit self segment.
        return cls(rows=rows, readers=rows, depth=depth + 1, capacity=capacity)


class QSAGraphBuffers(BaseAttnMetadata):
    """Stable QSA inputs and write addresses for one captured shape."""

    def __init__(self, dummy, cfg, shape: QSAGraphShape, history_len):
        self.shape = shape
        self.last_indices = None
        # Warmup and capture must never address live KV pages.
        self.dummy = dummy = dummy[:shape.rows]
        slots = dummy.new_full((shape.readers, shape.capacity), 0, dtype=torch.int32)
        slots[:, 0].copy_(dummy[:1])
        targets = QSAWrites(dummy.clone(), dummy.new_zeros(shape.rows, 3),
                            dummy[:, None].expand(-1, cfg.indexer_compress_ratio).contiguous())
        windows = dummy.new_full((shape.rows, history_len + 1), -1)
        windows[:, -1].copy_(dummy)
        self.qsa = QSAMetadata.allocate(slots, targets, windows, shape.depth, cfg)
        self.qsa.query_edges.zero_()
        self.qsa.query_edges[:, 1:] = 1
        self.qsa.query_to_worker.zero_()

    def get_last_indices(self, bs):
        # Capture all request slots. GraphRunner returns only live logits.
        return self.last_indices

    def stage(self, cache: Qwen4CacheMetadata):
        dummy = self.dummy
        views, writes = cache.views, cache.writes
        dst = self.qsa
        targets = dst.writes
        written, nw = len(writes.slots), len(writes.index_windows)
        dst.ple_windows[:written].copy_(cache.ple_windows)
        targets.slots[:written].copy_(writes.slots)
        targets.positions[:written].copy_(writes.positions)
        targets.index_windows[:nw].copy_(writes.index_windows)
        # Unused windows write to distinct reserved slots, including the first few decode steps.
        targets.index_windows[nw:].copy_(dummy[nw:, None])
        if written < len(dummy):
            dst.ple_windows[written:].fill_(-1)
            dst.ple_windows[written:, -1].copy_(dummy[written:])
            targets.slots[written:].copy_(dummy[written:])
            targets.positions[written:].zero_()
        for i, view in enumerate(views):
            dst.slots[i, :len(view.slots)].copy_(view.slots)
        if written < len(dummy):
            dst.slots[len(views):, 0].copy_(dummy[-1:])
            dst.query_positions[written:].zero_()
        dst.fill(views)


class Qwen4GraphIO(SharedGraphIO):
    """Select a captured QSA profile from the batch size and longest visible history."""

    def __init__(self, session, depth, prefill_rows=()):
        super().__init__(session, depth, prefill_rows)
        self.buffers = {}
        self.limit = _dense_limit(session._model_config)

    def capacity(self, length):
        return self.limit if length <= self.limit else 1 << (length - 1).bit_length()

    def init_attention_buffers(self, max_seq_len, bs_list):
        s = self.session
        # Keep scratch windows separate from the pages used for padded decode workers.
        count = max(self.max_graph_bs, max(self.prefill_rows, default=0))
        extra_pages = (count + s.page_size - 1) // s.page_size
        self.dummy_slots = s.page_allocator.alloc_pages(self.max_graph_bs + extra_pages)
        pages = self.dummy_slots[self.max_graph_bs:]
        self.scratch = (pages[:, None].long() + torch.arange(s.page_size, device=s.device)).flatten()[:count]
        pool = s.kv_cache
        pool.rope_positions[self.scratch] = 0
        pool.token_ids[self.scratch] = 0
        pool.raw_index_keys[:, self.scratch] = 0
        self.capacities = [self.limit]
        while self.capacities[-1] < max_seq_len:
            self.capacities.append(1 << self.capacities[-1].bit_length())
        if self.prefill_rows:
            max_rows = max(self.prefill_rows)
            budget = s.max_prefill_rows
            s.max_prefill_rows = min(max_rows, budget) if budget is not None else max_rows

    def prepare_attention_for_capture(self, batch, blocks, lengths=None):
        model = self.session.engine.model.model
        rows = len(batch.input_ids)
        profiles = {}
        # Dense and sparse capacities expose the same selected width to attention.
        fa2_plans = {}
        for capacity in reversed(self.capacities):
            if batch.is_prefill:
                shape = QSAGraphShape.prefill(rows, capacity, depth=self.depth, max_graph_bs=self.max_graph_bs)
            else:
                shape = QSAGraphShape.decode(rows, capacity, depth=self.depth)
            buffers = QSAGraphBuffers(self.scratch, model.config, shape, model.ple_history_len)
            buffers.qsa.fa2_plans = fa2_plans
            if batch.is_prefill:
                buffers.last_indices = self.scratch.new_zeros(batch.size)
            profiles[shape] = buffers
        self.buffers.update(profiles)
        return profiles

    def select_decode(self, batch, max_length):
        return QSAGraphShape.decode(batch.padded_size, self.capacity(max_length), depth=self.depth)

    def select_prefill(self, jobs):
        if len(jobs) > self.max_graph_bs or torch.cuda.current_stream() != self.session.engine.stream:
            return None
        # Apply the same nonempty-context filter as Session before allocating any pages.
        rows = longest = 0
        for job in jobs:
            context = [b.num_tokens for b in job.context if b.num_tokens]
            n = job.input_ids.numel()
            if len(context) + 1 > self.depth:
                return None
            longest = max(longest, sum(context) + job.block.num_tokens + n)
            rows += n
        if longest > self.capacities[-1]:
            return None
        capacity = self.capacity(longest)
        for size in self.prefill_rows:
            if rows <= size:
                return QSAGraphShape.prefill(size, capacity, depth=self.depth, max_graph_bs=self.max_graph_bs)
        return None

    def prepare_for_replay(self, batch):
        model = self.session.engine.model.model
        cache = prepare_cache(batch, batch.mrope_positions, model.config, model.ple_history_len)
        shape = batch.attn_metadata.graph_buffers
        buffers = self.buffers[shape]
        if batch.is_prefill:
            self.prefill_inputs.copy_from(self.session, batch, shape.rows)
            buffers.last_indices[:batch.size].copy_(batch.attn_metadata.last_indices)
        buffers.stage(cache)
        return shape

    def destroy_capture_graph(self):
        super().destroy_capture_graph()
        self.buffers.clear()
