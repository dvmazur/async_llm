"""Align emitted Doom role tokens with the trace rows that predicted them."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from minisgl.training import RecordedAsyncLLM

from minisgl_examples.training.recording import build_training_example, record_sample


@dataclass(frozen=True)
class Forward:
    logits: torch.Tensor | None
    block_id: int
    row_cursor: int
    batch_cursor: int
    write_end: int


@dataclass(frozen=True)
class Prediction:
    token: int
    row: int
    logprob: float
    role: str
    step: int


class TargetRecorder:
    """Attach step and role labels as predictions from RecordedAsyncLLM are consumed."""

    def __init__(self, recorded: RecordedAsyncLLM):
        self.recorded = recorded
        self.step = 0
        self.samples = {}

    def __getattr__(self, name):
        return getattr(self.recorded, name)

    async def __call__(self, *args, **kwargs):
        trace = self.recorded.get_trace()
        row_cursor, batch_cursor = trace.num_tokens, len(trace.batches)
        result = await self.recorded.forward(*args, **kwargs)
        return Forward(
            None if result.logits is None else result.logits.detach().clone(),
            result.block.block_id,
            row_cursor,
            batch_cursor,
            result.block.num_tokens,
        )

    def prediction(self, output: Forward, token: int, role: str) -> Prediction:
        pending = {}
        record_sample(
            self.recorded,
            pending,
            block_id=output.block_id,
            write_end=output.write_end,
            row_cursor=output.row_cursor,
            batch_cursor=output.batch_cursor,
            token=token,
            logits=output.logits.flatten(),
        )
        row, (token, logprob) = next(iter(pending.items()))
        return Prediction(token, row, logprob, role, self.step)

    def greedy(self, output: Forward, *, role: str) -> Prediction:
        token = int(output.logits.flatten().argmax().item())
        return self.prediction(output, token, role)

    def emit(self, prediction: Prediction) -> None:
        if prediction.row in self.samples:
            raise RuntimeError("A sampled token was labeled twice")
        self.samples[prediction.row] = {**asdict(prediction), "emission": len(self.samples)}

    def record_decision(self, output, token):
        self.emit(self.prediction(output, int(token), "actor"))

    def export(self):
        labels = {row: (s["token"], s["logprob"]) for row, s in self.samples.items()}
        example = build_training_example(self.recorded, labels)
        return {
            **example,
            "trace": asdict(example["trace"]),
            "samples": [self.samples[row] for row in sorted(self.samples)],
        }
