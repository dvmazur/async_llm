import torch

from .mha_pool import MHAKVCache, PageTensor


class QSAPool(MHAKVCache):
    @staticmethod
    def slot_layout(num_layers, index_dim, ple_layers, ple_width, dtype):
        return {
            "token_ids": PageTensor((), (), torch.int32),
            "rope_positions": PageTensor((), (3,), torch.int32),
            "index_keys": PageTensor((num_layers,), (index_dim,), dtype),
            **{layer - 1: PageTensor((), (ple_width,), dtype) for layer in ple_layers},
        }

    def __init__(self, buffers):
        super().__init__(buffers)
        self.request_edges = {}
        self.block_edges = {}
        self.rotary = None
        self.indexers = ()
        self.token_ids = buffers["token_ids"].flatten()
        self.rope_positions = buffers["rope_positions"].flatten(0, 1)
        self.index_keys = buffers["index_keys"].flatten(1, 2)
        self.ple_conv = {layer: data.flatten(0, 1) for layer, data in buffers.items()
                         if isinstance(layer, int)}

    def copy_slots(self, source, destination):
        super().copy_slots(source, destination)
        self.index_keys.index_copy_(1, destination, self.index_keys.index_select(1, source))
        for table in (self.token_ids, self.rope_positions, *self.ple_conv.values()):
            table.index_copy_(0, destination, table.index_select(0, source))

    def release_block(self, block_id):
        self.block_edges.pop(block_id, None)

    def merge_blocks(self, destination, left, right):
        """Restore crossing groups and shift right-hand group keys into the merged frame."""
        from minisgl.models.qwen4_exp_qsa import group_keys, rotate

        left_edges = self.block_edges.get(left.block_id, {})
        right_edges = self.block_edges.get(right.block_id, {})
        if not left_edges and not right_edges:
            return
        left_len = destination.num_tokens // 2 if left is right else destination.num_tokens - right.num_tokens
        left_span = left_len if left.mrope_span_override is None else left.mrope_span_override
        right_len = destination.num_tokens - left_len
        merged_edges = {}
        slots = destination.token_slots_tensor().long()
        self.rope_positions[slots[left_len:]] += left_span
        if not left_len or not right_len:
            self.block_edges[destination.block_id] = (left_edges if left_len else right_edges).copy()
            return
        for idx, indexer in enumerate(self.indexers):
            r = indexer.compress_ratio
            a_head, a_tail = left_edges[idx]
            b_head, b_tail = right_edges[idx]
            # Edges are immutable across writes, so self-append and shared owners are safe.
            merged_edges[idx] = (
                torch.cat((a_head, b_head))[:r - 1].clone(),
                torch.cat((a_tail, b_tail))[-(r - 1):].clone(),
            )
            groups = self.index_keys[idx]
            internal = slots[left_len+r-1:]
            if len(internal):
                delta = torch.full_like(internal, left_span)
                keys = groups[internal]
                groups[internal] = rotate(keys.float()[:, None], self.rotary, delta)[:, 0].to(keys.dtype)
            across = torch.cat((a_tail, b_head))
            if len(across) >= r:
                win = across.unfold(0, r, 1).transpose(1, 2)
                start = left_len - len(a_tail)
                pos = torch.arange(start, start+len(win), device=slots.device)
                coords = self.rope_positions[slots[pos]]
                groups[slots[pos+r-1]] = group_keys(indexer, self.rotary, win, coords)
        self.block_edges[destination.block_id] = merged_edges
