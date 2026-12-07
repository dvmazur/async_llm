"""Measure independent async-thoughts users sharing one mini-SGLang engine."""
import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import random
import importlib.metadata
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import pynvml
import torch
from minisgl.core import SamplingParams
from minisgl.llm import AsyncLLM
from minisgl_examples.demos.async_thoughts import demo


def problem(i):
    values = ", ".join(str(x) for x in range(i + 5, i + 9))
    return demo.DEFAULT_PROBLEM.replace("5, 6, 7, 8", values)


class BatchStats:
    def __init__(self, llm):
        session = llm.async_engine.session
        self.counts = defaultdict(Counter)
        self.replays = Counter()
        self.replay_shapes = Counter()
        self.probes = 0
        forward = session._forward

        def counted(batch, *args, **kwargs):
            self.phase = "mixed" if batch.is_mixed else batch.phase
            self.counts[self.phase][batch.size] += 1
            return forward(batch, *args, **kwargs)

        session._forward = counted
        if session.graph_runner is not None:
            replay = session.graph_runner.replay

            def observed(batch):
                self.replays[self.phase] += 1
                if batch.is_decode:
                    shape = f"decode workers {batch.size}->{batch.padded_size}"
                else:
                    capacity = batch.attn_metadata.graph_buffers.rows
                    shape = f"prefill rows {batch.input_ids.numel()}->{capacity}"
                self.replay_shapes[shape] += 1
                return replay(batch)

            session.graph_runner.replay = observed

    def reset(self):
        self.counts.clear()
        self.replays.clear()
        self.replay_shapes.clear()
        self.probes = 0


class BusySampler:
    """NVML busy is the fraction of the device sample window running any kernel."""
    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        device = torch.cuda.get_device_properties(0)
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{device.uuid}")
        self.thread = threading.Thread(target=self.collect)

    def collect(self):
        while not self.stop.wait(.2):
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            self.samples.append((time.monotonic(), util.gpu))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        pynvml.nvmlShutdown()


class LayerTimers:
    """Rotate one sampled instance of each sublayer kind per forward on the model stream."""
    def __init__(self, llm):
        self.llm = llm
        self.selected = {}
        self.phase = None
        self.pairs = defaultdict(list)
        self.groups = defaultdict(list)
        self.orders = {}
        self.rng = random.Random(17)
        for layer in llm.engine.model.model.layers.op_list:
            if layer._is_linear:
                self.groups["GDN"].append((layer.linear_attn, "forward"))
            else:
                self.groups["QSA"].append((layer.self_attn.module, "forward_paged"))
            self.groups["MoE"].append((layer.mlp, "forward"))
            if layer.ple is not None:
                self.groups["PLE"].append((layer.ple, "forward"))
            for name, residual in [("attention", layer.attn_hyper_connection),
                                   ("mlp", layer.mlp_hyper_connection)]:
                for method in ["forward", "combine"]:
                    self.groups[f"hyper_{name}_{method}"].append((residual, method))

    def record(self, label, fn, args, kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn(*args, **kwargs)
        end.record()
        self.pairs[self.phase, label].append((start, end))
        return result

    def install(self, stack):
        session = self.llm.async_engine.session
        forward = session._forward

        def select(batch, *args, **kwargs):
            self.phase = "mixed" if batch.is_mixed else batch.phase
            for label, instances in self.groups.items():
                order = self.orders.setdefault((self.phase, label), [])
                if not order:
                    order.extend(range(len(instances)))
                    self.rng.shuffle(order)
                self.selected[label] = order.pop()
            return self.record("whole_forward", forward, (batch, *args), kwargs)

        stack.enter_context(patch.object(session, "_forward", select))
        for label, instances in self.groups.items():
            for index, (obj, method) in enumerate(instances):
                original = getattr(obj, method)

                def timed(*args, _fn=original, _label=label, _idx=index, **kwargs):
                    if self.selected.get(_label) == _idx:
                        return self.record(_label, _fn, args, kwargs)
                    return _fn(*args, **kwargs)

                stack.enter_context(patch.object(obj, method, timed))

    def result(self):
        # The caller synchronized once after the entire cohort completed.
        result = defaultdict(dict)
        for (phase, label), pairs in self.pairs.items():
            times = [start.elapsed_time(end) for start, end in pairs]
            instances = len(self.groups[label]) if label != "whole_forward" else 1
            result[phase][label] = dict(calls=len(times), instances=instances, total_ms=sum(times),
                                        mean_ms=statistics.mean(times), p50_ms=statistics.median(times))
        return result


async def workload(llm, concurrency, users, think, answer):
    gate = asyncio.Semaphore(concurrency)

    async def user(i):
        async with gate:
            cfg = demo.DemoConfig(model=llm.config.model_path, problem=problem(i),
                                  max_steps=think, max_answer_tokens=answer)
            started = time.monotonic()
            thoughts, written = await demo._run_loop(cfg, llm, llm.tokenizer, demo.Prompting(cfg.problem))
            return dict(problem=i, elapsed_s=time.monotonic() - started,
                        thinker=len(thoughts), writer=len(written),
                        thought_ids=thoughts, answer_ids=written)

    return await asyncio.gather(*(user(i) for i in range(users)))


async def measure(llm, args):
    # The training demo reads .vocab. Qwen4 exposes the same mapping via get_vocab().
    if not hasattr(llm.tokenizer, "vocab"):
        llm.tokenizer.vocab = llm.tokenizer.get_vocab()
    from minisgl.models.qwen3_5_delta import _fla_chunk
    if args.require_fla and _fla_chunk is None:
        raise RuntimeError("The matrix requires the installed FLA kernels")
    stats = BatchStats(llm)
    probe = demo.ModeSwitchProbe.check_continue_writing

    async def count_probe(*a, **kw):
        stats.probes += 1
        return await probe(*a, **kw)

    gen = llm.async_generate
    def greedy(*a, **kw):
        kw["sampling_params"] = SamplingParams(temperature=0, top_p=1)
        return gen(*a, **kw)

    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(demo.ModeSwitchProbe, "check_continue_writing", count_probe))
            stack.enter_context(patch.object(llm, "async_generate", greedy))
            quiet = stack.enter_context(open(os.devnull, "w"))
            stack.enter_context(contextlib.redirect_stdout(quiet))
            for c in args.concurrency:
                print(f"warmup C={c}", file=sys.stderr, flush=True)
                await workload(llm, c, c, 24, 10)
                torch.cuda.synchronize()
                stats.reset()
                timers = None
                with contextlib.ExitStack() as measurement:
                    if args.profile:
                        timers = LayerTimers(llm)
                        timers.install(measurement)
                    sampler = measurement.enter_context(BusySampler())
                    print(f"measure C={c}", file=sys.stderr, flush=True)
                    start = time.monotonic()
                    rows = await workload(llm, c, args.users, args.think, args.answer)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                for row in rows:
                    for key in ("thought_ids", "answer_ids"):
                        ids = row.pop(key)
                        row[key + "_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                        if key == "answer_ids":
                            row["answer_text"] = llm.tokenizer.decode(ids)
                assert all(r["writer"] for r in rows), rows
                assert sampler.samples, "NVML sample stream empty"
                if args.graphs and not stats.replays["decode"]:
                    raise RuntimeError("Graph configuration never replayed a decode graph")
                result = dict(model=llm.config.model_path, gpu=torch.cuda.get_device_name(0),
                              concurrency=c, users=rows, elapsed_s=elapsed,
                              thinker=sum(r["thinker"] for r in rows), writer=sum(r["writer"] for r in rows),
                              fla_version=importlib.metadata.version("fla-core") if _fla_chunk else None,
                              transformers_version=importlib.metadata.version("transformers"),
                              torch_version=torch.__version__,
                              reserved_request_slots=llm.config.max_running_req,
                              shared_gdn_bf16_state=llm.config.shared_gdn_bf16_state,
                              budgets=[args.think, args.answer], graphs=args.graphs, graph_sizes=llm.config.cuda_graph_bs,
                              batch_counts=stats.counts, graph_replays=stats.replays, probes=stats.probes,
                              graph_shapes=stats.replay_shapes,
                              nvml_gpu_busy_pct=statistics.mean(v for _, v in sampler.samples),
                              nvml_samples=len(sampler.samples), profile=timers.result() if timers else None,
                              profile_method="one_instance_per_group_per_forward" if timers else None)
                result["generated_tps"] = (result["thinker"] + result["writer"]) / elapsed
                result["answer_tps"] = result["writer"] / elapsed
                path = args.out / f"{Path(args.model).name}-g{int(args.graphs)}-c{c}-{'profile' if args.profile else 'speed'}.json"
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(result, indent=2))
                temp.replace(path)
                print(f"{path.name} {result['generated_tps']:.2f} TPS", file=sys.stderr, flush=True)
    finally:
        await llm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 10])
    parser.add_argument("--reserved-request-slots", type=int, default=32)
    parser.add_argument("--require-fla", action="store_true")
    parser.add_argument("--bf16-gdn-state", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--think", type=int, default=128)
    parser.add_argument("--answer", type=int, default=96)
    args = parser.parse_args()
    if args.users < max(args.concurrency):
        parser.error("users must cover all requested concurrency levels")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)
    llm = AsyncLLM(args.model, quantization="fp8", dtype=torch.bfloat16,
                   trust_remote_code="Qwen4-35B" in args.model,
                   attention_backend="fi", max_seq_len_override=1024,
                   max_running_req=args.reserved_request_slots, shared_gdn_bf16_state=args.bf16_gdn_state,
                   max_prefill_rows=256, page_size=16, num_page_override=512,
                   cuda_graph_bs=[1, 2, 4, 8, 12, 16, 20] if args.graphs else [],
                   cuda_graph_max_bs=20 if args.graphs else 0,
                   shared_cuda_graph_max_depth=4,
                   shared_cuda_graph_prefill_rows=[32, 256] if args.graphs else [],
                   use_pynccl=False)
    asyncio.run(measure(llm, args))


if __name__ == "__main__":
    main()
