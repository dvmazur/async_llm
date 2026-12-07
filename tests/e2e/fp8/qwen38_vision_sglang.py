"""Independent SGLang control using the precise token IDs and pixel tensors of the HF oracle."""
import sys
from pathlib import Path

import torch

from .qwen38_forward import trust_checkpoint_processor

from .sglang_capture import capture_directory, generate, install_observer

if __name__ in ("__main__", "__mp_main__"):
    install_observer()


def collect(model, reference, directory):
    import sglang

    ref = torch.load(reference, map_location="cpu", weights_only=True)
    directory.mkdir(parents=True, exist_ok=True)
    with capture_directory() as capture:
        engine = sglang.Engine(model_path=model, trust_remote_code=trust_checkpoint_processor(model), tp_size=1, dtype="bfloat16", context_length=1024,
                               chunked_prefill_size=512, max_running_requests=2, max_total_tokens=2048,
                               max_mamba_cache_size=8, mem_fraction_static=.96, ple_offload_embedding=True,
                               disable_cuda_graph=True, random_seed=0)
        try:
            for label, keys in (("two", ["two"]), ("one", ["one"]), ("text", ["one", "follow_up_1"]),
                                ("last", ["one", "follow_up_1", "follow_up_2"]), ("plain", [])):
                if label in ("one", "two", "plain"):
                    engine.flush_cache()
                mm_args = {}
                ids = ref["plain_ids"].tolist()
                if keys:
                    turns = [ref[key] for key in keys]
                    ids = torch.cat([t["input_ids"] for t in turns], dim=1)[0].tolist()
                    images = {k: torch.cat([t[k] for t in turns if k in t]) for k in ("pixel_values", "image_grid_thw")}
                    images["mm_token_type_ids"] = torch.cat([
                        t.get("mm_token_type_ids", torch.zeros_like(t["input_ids"])) for t in turns], dim=1)
                    mm_args["image_data"] = [dict(format="processor_output", **images)]
                generate(engine, capture, directory / f"{label}.pt", ids, [13], **mm_args)
        finally:
            engine.shutdown()


if __name__ == "__main__":
    collect(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
