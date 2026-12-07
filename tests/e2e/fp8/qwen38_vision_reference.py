"""Compute the independent multimodal oracle in a process owning the whole GPU."""
from pathlib import Path
import sys

import torch
from transformers import AutoProcessor, DynamicCache

from tests.core.test_qwen3_5_vision_encoder import _make_hf_inputs
from .qwen38_reference import load_transformers
from .qwen38_forward import CASES, trust_checkpoint_processor


@torch.inference_mode()
def generate_reference(path, output):
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=trust_checkpoint_processor(path))
    one = _make_hf_inputs(processor, 1)
    two = _make_hf_inputs(processor, 2)
    text = processor.apply_chat_template(
        [{"role": "user", "content": "How many unique colours are there on the previous image?"}],
        add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt")
    second = _make_hf_inputs(processor, 1, text="What is the difference?")
    model = load_transformers(path)
    data = dict(one=dict(one), two=dict(two), follow_up_1=dict(text), follow_up_2=dict(second))
    data["plain_ids"] = torch.tensor(CASES[0][0])
    data["plain_logits"] = model(input_ids=data["plain_ids"][None].cuda(), use_cache=True,
                                 logits_to_keep=1).logits[0, -1].float().cpu()
    for key in ("one", "two"):
        inputs = {k: v.cuda() for k, v in data[key].items()}
        pos, _ = model.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"],
                                            image_grid_thw=inputs["image_grid_thw"])
        data[key+"_positions"] = pos[:, 0].cpu()
    inp = {k: v.cuda() for k, v in one.items()}
    data["tower"] = model.model.get_image_features(
        inp["pixel_values"], inp["image_grid_thw"]).pooler_output[0].float().cpu()
    ids = model.generate(**inp, max_new_tokens=10, do_sample=False)
    data["greedy_ids"] = ids[0, one["input_ids"].shape[-1]:].tolist()

    two_inputs = {k: v.cuda() for k, v in two.items()}
    data["last_logits_two_images"] = model(
        **two_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
    turns = (one, text, second)
    ids = torch.cat([t["input_ids"] for t in turns], dim=1).cuda()
    types = torch.cat([t.get("mm_token_type_ids", torch.zeros_like(t["input_ids"])) for t in turns], dim=1).cuda()
    grids = torch.cat([t["image_grid_thw"] for t in turns if "image_grid_thw" in t]).cuda()
    # HF 5.19's automatic cached continuation assumes text positions. Obtain
    # the later image's 3-D grid from HF itself, then pass each turn its slice.
    positions, _ = model.model.get_rope_index(ids, types, image_grid_thw=grids)
    cache = DynamicCache(config=model.config)
    start = 0
    for key, turn in zip(("first", "last_logits_ckpt_1", "ckpt_2_last_logits"), turns, strict=True):
        args = {k: v.cuda() for k, v in turn.items() if k != "attention_mask"}
        stop = start + args["input_ids"].shape[1]
        row = model(**args, position_ids=positions[:, :, start:stop], use_cache=True,
                    past_key_values=cache, logits_to_keep=1)
        data[key] = row.logits[0, -1].float().cpu()
        start = stop
    tower = model.model.visual.float()
    data["tower_fp32"] = tower(inp["pixel_values"].float(), grid_thw=inp["image_grid_thw"]).pooler_output.cpu()
    torch.save(data, output)


if __name__ == "__main__":
    generate_reference(sys.argv[1], Path(sys.argv[2]))
