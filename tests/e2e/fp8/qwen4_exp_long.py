"""Long-context QSA parity workers. Identical teacher histories for all engines."""
import argparse
import asyncio
import json
from pathlib import Path
import random
import sys

import torch

from .qwen4_exp_forward import trust_checkpoint_processor

from .sglang_capture import capture_directory, generate, install_observer

LENGTHS = (8192, 32768)
TEACHERS = ([561, 4087, 369, 220, 19, 20, 13, 198],
            [561, 4087, 369, 220, 19, 22, 21, 13])


def cases(length):
    # Deterministic token-ID corpus, including different content for each branch.
    # The cut is inside both a physical page and a logical QSA group.
    rng = random.Random(20261203 + length)
    cut = length * 3 // 4 + 1
    prefix = [rng.randrange(100, 32000) for _ in range(cut)]
    return [(prefix + [rng.randrange(100, 32000) for _ in range(length - cut)],
             list(teacher)) for teacher in TEACHERS]


def fixture_manifest(output):
    """Persist the exact token IDs used by all three isolated workers."""
    path = output / "long-fixtures.json"
    fixtures = {str(length): cases(length) for length in LENGTHS}
    encoded = json.dumps(fixtures, separators=(",", ":"))
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError(f"Different token histories in {path}")
    else:
        path.write_text(encoded)


@torch.inference_mode()
def transformers_worker(model_path, output):
    from .qwen4_exp_reference import load_transformers
    model = load_transformers(model_path)
    for length in LENGTHS:
        for i, (ids, teacher) in enumerate(cases(length)):
            path = output / f"transformers-{length}-{i}.pt"
            if path.exists():
                continue
            cache = None
            for start in range(0, length, 256):
                tokens = torch.tensor([ids[start:start + 256]], device="cuda")
                out = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                if start % 4096 == 0:
                    print("HF prefill", length, i, start, flush=True)
            values = [out.logits[0, -1].float().cpu()]
            for token in teacher:
                out = model(input_ids=torch.tensor([[token]], device="cuda"),
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                values.append(out.logits[0, -1].float().cpu())
            torch.save(torch.stack(values), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            del out, cache


def sglang_worker(model_path, output):
    import sglang
    with capture_directory() as capture:
        engine = sglang.Engine(model_path=model_path, trust_remote_code=trust_checkpoint_processor(model_path),
                               tp_size=1, dtype="bfloat16",
                               context_length=33024, chunked_prefill_size=512,
                               max_total_tokens=33280, max_running_requests=1,
                               max_mamba_cache_size=8, mem_fraction_static=.96,
                               ple_offload_embedding=True, disable_cuda_graph=True, random_seed=0)
        try:
            for length in LENGTHS:
                for i, (ids, teacher) in enumerate(cases(length)):
                    engine.flush_cache()
                    forced = teacher + [13]
                    path = output / f"sglang-{length}-{i}.pt"
                    generate(engine, capture, path, ids, forced)
                    assert json.loads(path.with_suffix(".json").read_text())["modes"] == ["prefill"] + ["decode"] * 8
        finally:
            engine.shutdown()


if __name__ in ("__main__", "__mp_main__") and "sglang" in sys.argv:
    install_observer()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["sglang", "transformers", "mini"])
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixture_manifest(args.output)
    if args.engine == "mini":
        from .qwen4_exp_long_mini import run_mini
        asyncio.run(run_mini(args.model, args.output))
    else:
        {"sglang": sglang_worker, "transformers": transformers_worker}[args.engine](args.model, args.output)
