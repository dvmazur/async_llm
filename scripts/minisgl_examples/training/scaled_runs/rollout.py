import asyncio
import os
import sys

from minisgl.layers.norm import RMSNorm

from minisgl_examples.training.scaled_runs.math500_eval import measure, merge

_engine_rmsnorm_forward = RMSNorm.forward


def _headwise_rmsnorm(self, x):
    if x.ndim != 3:
        return _engine_rmsnorm_forward(self, x)
    # FlashInfer requires a 2-D matrix; each token/head is an independent row.
    matrix = x.reshape(-1, x.shape[-1]).contiguous()
    return _engine_rmsnorm_forward(self, matrix).reshape(x.shape)


RMSNorm.forward = _headwise_rmsnorm

if sys.argv[1:2] == ["merge"]:
    # This job uses dense LoRA; skip PEFT's optional quantized torchao dispatcher.
    from peft.tuners.lora import torchao as peft_torchao

    peft_torchao.is_torchao_available = lambda: False


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge(*sys.argv[2:])
    else:
        asyncio.run(measure(os.environ["ROLLOUT_ROLE"]))
