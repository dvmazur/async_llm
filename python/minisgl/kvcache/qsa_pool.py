import torch

from .mha_pool import MHAKVCache


def extra_bytes_per_token(config, dtype):
    hf = config.qwen4_text
    width = config.num_kv_layers * hf.indexer_head_dim + len(hf.ple_layer_ids) * hf.hc_count * hf.hidden_size
    return 16 + width * dtype.itemsize


class QSAPool(MHAKVCache):
    stores_unrotated_keys = False

    def __init__(self, *, hf, **kwargs):
        super().__init__(**kwargs)
        slots = kwargs["num_pages"] * kwargs["page_size"]
        self.request_edges = {}
        self.token_ids = torch.empty(slots, device=self.device, dtype=torch.int32)
        self.rope_positions = torch.empty(slots, 3, device=self.device, dtype=torch.int32)
        self.index_keys = torch.empty(self.num_layers, slots, hf.indexer_head_dim,
                                      device=self.device, dtype=self.dtype)
        self.ple_conv = {
            layer - 1: torch.empty(slots, hf.hc_count * hf.hidden_size, device=self.device, dtype=self.dtype)
            for layer in hf.ple_layer_ids
        }

    def copy_extra_slots(self, source, destination):
        self.index_keys.index_copy_(1, destination, self.index_keys.index_select(1, source))
        for table in (self.token_ids, self.rope_positions, *self.ple_conv.values()):
            table.index_copy_(0, destination, table.index_select(0, source))
