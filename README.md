<a href='https://arxiv.org/abs/2609.35427'><img src='https://img.shields.io/badge/ArXiv-PDF-red' height="25"></a> &nbsp;
<a href='https://dvmazur.github.io/async_llm/'><img src='https://img.shields.io/badge/Project-Page-Green' height="25"></a> &nbsp;
<a href='https://huggingface.co/papers/2609.35427'><img src='https://img.shields.io/badge/HF%20%F0%9F%A4%97-Paper-yellow' height="25"></a> &nbsp;

# AsyncLLM: LLMs are General Asynchronous Agents

Official implementation of the paper `LLMs are General Asynchronous Agents`.

AsyncLLM lets you build **training-free asynchronous LLM agents** with Python's `async`/`await`.
An agent is a set of asyncio coroutines that run LLM inference at the same time. Each coroutine
writes to its own **`CacheBlock`** and sees the other coroutines' progress in real time through
**cache views**. This lets one model listen while it thinks, react to streaming video or logs, and
split work across parallel sub-agents, with no task-specific training.

- **Programming model:** coroutines, cache blocks, and cache views, coordinated with ordinary
  `asyncio` primitives (`Event`, `Lock`, `Queue`, ...).
- **Shared-memory inference:** a forward pass can attend to any ordered list of cache blocks. This
  works for full attention, Gated DeltaNet, and multimodal (MRoPE) layers, so hybrid and vision
  Qwen 3.5+ models are supported.
- **Inference engine:** requests from all coroutines are gathered and run as balanced batches.
  The engine is built on [Mini-SGLang](https://github.com/sgl-project/mini-sglang).

---

## Demo
<div align="center">
  <picture>
  <img src="assets/doom_streams.gif" width="80%">
  </picture>
  <br>
  <div align="center" width="80%">
  <em>An LLM agent playing Doom with concurrent streams over a shared cache.</em>
  </div>
  <br>
</div>

## Installation

Linux + NVIDIA GPU only; we build against CUDA 13.0. We recommend [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Some kernels are JIT-compiled, so make sure the CUDA Toolkit (`nvcc`) matches your driver.
You can also use the provided [`Dockerfile`](./Dockerfile).

## Example: think and speak at the same time

A "thinker" coroutine reasons in the background. After each finished paragraph, a "writer" gives
the user a one-line summary. The writer's view includes the thinker's block, so it reads the
reasoning directly from shared memory. The thinker's view leaves out the writer's block, so it is
not distracted by the summaries.

```python
import asyncio, torch
from minisgl.llm import AsyncLLM
from minisgl.shared_cache import AsyncContext

PROMPT = "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n"

async def main():
    api = AsyncLLM("Qwen/Qwen3.5-9B", dtype=torch.bfloat16, memory_ratio=0.9)
    encode = lambda text: api.tokenizer.encode(text, add_special_tokens=False)
    prompt_block, thinker_block, writer_block = [await api.create_block() for _ in range(3)]
    paragraph_finished = asyncio.Event()  # thinker -> writer synchronization

    await api.forward(encode(PROMPT), write_to=prompt_block)  # prefill the prompt

    async def generate(prefix, cache_view, stop, max_steps=1024):
        """Feed `prefix`, then decode into the last block of `cache_view` until `stop`."""
        ids = encode(prefix)
        if len(ids) > 1:
            await api.forward(ids[:-1], cache_view=cache_view)
        ctx = AsyncContext(cache_view=cache_view)
        async for token_id in api.async_generate(ctx, first_token_id=ids[-1], max_steps=max_steps):
            token = api.tokenizer.decode(token_id)
            yield token
            if stop in token:
                break

    async def thinker_coro():
        try:
            async for token in generate("<think>\n", [prompt_block, thinker_block], stop="</think>"):
                if "\n\n" in token:
                    paragraph_finished.set()  # notify the writer
        finally:
            paragraph_finished.set()

    think_in_background = asyncio.create_task(thinker_coro())
    while not think_in_background.done():
        await paragraph_finished.wait()  # wait for background thoughts
        paragraph_finished.clear()
        async for token in generate(
            "...</think> Summary:", [prompt_block, thinker_block, writer_block], stop="\n"
        ):  # the writer sees the thinker's block as it grows
            print(token, end="", flush=True)

    await api.close()

asyncio.run(main())
```

Both coroutines are batched into the same forward passes automatically. For custom scaffolding,
`api.forward(...)` (or `await api(...)`) runs a single pass that returns raw logits. Depending on
its arguments, it prefills a block, runs one decode step, or runs a prefill conditioned on a view.
`api.sample(...)` samples from logits with the model's generation config. You can use it for
probes, e.g. reading the next-token distribution over a fixed set of actions.

## Demos

**Asynchronous thinking:** concurrent thinker and writer streams with a shared-cache
readiness probe, based on [AsyncReasoning](https://arxiv.org/abs/2512.10931).
See the [async-thoughts README](./scripts/async_thoughts/README.md) for setup and usage.

### Coming soon 🚧

More demos from the paper are on the way, all built on the same Qwen 3.x models with no fine-tuning:

- 🎮 **Doom agents** that plan in the background while a fast probe picks actions frame by frame
- 🎥 **Streaming video commentary** that watches, thinks, and speaks up when something happens
- 🖥️ **System monitoring** that reads live logs and flags anomalies as they happen
- 🤖 **Self-defined agents**, where the model writes its own AsyncLLM coroutines

## Cite

If you found this work useful, please consider citing:

```
@misc{yakushev2026llmsgeneralasynchronousagents,
      title={LLMs are General Asynchronous Agents},
      author={George Yakushev and Denis Mazur and Vladimir Bartenev and Vyacheslav Zhdanovskiy and Timofey Byzov and Vladimir Kaurkin and Vadim Pastushenko},
      year={2026},
      eprint={2609.35427},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.35427},
}
```

## Rover experiments

The rover branch adds Gazebo/ROS 2 simulation, direct LLM driving and sensor-only mapping.
Online exploration with Qwen 27B, concurrent shared-cache streams and model-selected
candidate waypoints is described in [candidate navigation](robot_sim/CANDIDATE_NAVIGATION.md).
The paired geometric versus Qwen candidate-generation experiment is documented in
[candidate experiments](robot_sim/CANDIDATE_EXPERIMENT.md).
Measured paired-trial results and video links are in
[experiment results](robot_sim/CANDIDATE_EXPERIMENT_RESULTS.md).
The matched-scene experiment with direct forward/left/right/stop commands,
without Nav2 or candidate waypoints, is described in
[direct command control](robot_sim/DIRECT_COMMAND_EXPERIMENT.md).
Completed direct-command trials and their comparison with both waypoint methods
are summarized in [direct command results](robot_sim/DIRECT_COMMAND_EXPERIMENT_RESULTS.md).

### Physical rover

Run the launcher from the repository root on the Mac that can SSH to the rover
and the inference server. The first check uses the real sensors and Qwen with
motor output disabled.

```bash
./robot_sim/scripts/rover-qwen.sh start --server h100 --rover 80 --model 27b \
  --strategy 5 --trajectory-steps 5 --task "Find a box." --duration 180 --dry-run
```

Strategy 5 plans ahead while the rover executes its current trajectory and
checks the prepared plan against fresh observations before it can continue.
It requires the H100 profile. That profile uses one GPU for 27B and 35B, and
two for 122B. The legacy profile uses two RTX 3090s for 27B.

The [launcher guide](robot_sim/LIVE_ROVER_START.md) covers strategies 1–5, model
and GPU selection, live view, timing traces and the Strategy 5 experiment flags.
See the [H100 setup notes](robot_sim/LIVE_H100.md) for GPU and model service details.

See [robot_sim/DEPLOYMENT.md](robot_sim/DEPLOYMENT.md) for the double_p environment and server setup,
[robot_sim/ROVER.md](robot_sim/ROVER.md) for the robot, and [robot_sim/MAPPING.md](robot_sim/MAPPING.md) for SLAM.
