"""Distributed HF Trainer entry point for dense LoRA execution-trace replay."""

from types import MethodType

from transformers import Trainer

from minisgl_examples.training.trainer_hf import TraceSFTTrainer


def replay_forward(self, traces, labels, shift_labels=None, num_items_in_batch=None):
    # Reuse the pinned replay loss inside DDP's forward so its reducer sees the graph.
    return TraceSFTTrainer.compute_loss(
        self.replay_options,
        self,
        {"traces": traces, "labels": labels},
        num_items_in_batch=num_items_in_batch,
    )


class DistributedTraceSFTTrainer(Trainer):
    def __init__(self, *args, loss_chunk_size=128, loss_checkpointing=True, **kwargs):
        from types import SimpleNamespace

        model = kwargs["model"]
        model.replay_options = SimpleNamespace(
            loss_chunk_size=loss_chunk_size, loss_checkpointing=loss_checkpointing
        )
        model.forward = MethodType(replay_forward, model)
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = model(**inputs, num_items_in_batch=num_items_in_batch)
        # Trainer supplies the global supervised-token count across accumulation
        # and ranks. DDP averages gradients, so undo that average exactly once.
        if num_items_in_batch is not None:
            loss = loss * self.args.world_size
        return (loss, {"loss": loss}) if return_outputs else loss
