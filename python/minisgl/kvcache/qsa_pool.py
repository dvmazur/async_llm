import torch

from .mha_pool import MHAKVCache, PageTensor


class QSAPool(MHAKVCache):
    @staticmethod
    def slot_layout(num_layers, index_dim, ple_layers, ple_width, dtype):
        return {
            "token_ids": PageTensor((), (), torch.int32),
            "rope_positions": PageTensor((), (3,), torch.int32),
            "raw_index_keys": PageTensor((num_layers,), (index_dim,), dtype),
            "index_window_keys": PageTensor((num_layers,), (index_dim,), dtype),
            **{layer - 1: PageTensor((), (ple_width,), dtype) for layer in ple_layers},
        }

    def __init__(self, buffers, *, rotary, indexers):
        super().__init__(buffers)
        self.rotary = rotary
        self.indexers = tuple(indexers)
        if tuple(indexer.kv_idx for indexer in self.indexers) != tuple(range(self.num_layers)):
            raise ValueError("Expected one indexer per KV layer in KV cache order")
        self.token_ids = buffers["token_ids"].flatten()
        self.rope_positions = buffers["rope_positions"].flatten(0, 1)
        self.raw_index_keys = buffers["raw_index_keys"].flatten(1, 2)
        self.index_window_keys = buffers["index_window_keys"].flatten(1, 2)
        self.ple_conv = {layer: data.flatten(0, 1) for layer, data in buffers.items()
                         if isinstance(layer, int)}

    def copy_slots(self, source, destination):
        super().copy_slots(source, destination)
        for keys in (self.raw_index_keys, self.index_window_keys):
            keys.index_copy_(1, destination, keys.index_select(1, source))
        for table in (self.token_ids, self.rope_positions, *self.ple_conv.values()):
            table.index_copy_(0, destination, table.index_select(0, source))

    def store_index_keys(self, layer, write_slots, windows, raw):
        # Even a short write with no complete window can be read across a block boundary.
        self.raw_index_keys[layer].index_copy_(0, write_slots, raw)
        self._update_index_windows(layer, windows)

    def _update_index_windows(self, layer, windows):
        """Cache each complete window at its last slot using the first token's mRoPE."""
        if len(windows) == 0:
            return
        raw_groups = self.raw_index_keys[layer, windows]
        positions = self.rope_positions[windows[:, 0]]
        keys = self.indexers[layer].group_keys(raw_groups, positions, self.rotary)
        self.index_window_keys[layer].index_copy_(0, windows[:, -1], keys)

    def on_blocks_merged(self, destination, left, right):
        """Shift the right-hand windows and rebuild only those crossing the join."""
        left_len = destination.num_tokens // 2 if left is right else destination.num_tokens - right.num_tokens
        if not left_len or left_len == destination.num_tokens:
            return
        left_span = left_len if left.mrope_span_override is None else left.mrope_span_override
        slots = destination.token_slots_tensor().long()
        self.rope_positions[slots[left_len:]] += left_span
        for layer, indexer in enumerate(self.indexers):
            keep = indexer.compress_ratio - 1
            internal = slots[left_len + keep:]
            if len(internal):
                keys = self.index_window_keys[layer, internal]
                self.index_window_keys[layer, internal] = indexer.shift_window_keys(keys, left_span, self.rotary)
            join = slots[max(0, left_len - keep):left_len + keep]
            if len(join) >= indexer.compress_ratio:
                self._update_index_windows(layer, join.unfold(0, indexer.compress_ratio, 1))
