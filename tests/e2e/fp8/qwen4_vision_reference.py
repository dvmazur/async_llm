"""Compute the independent multimodal oracle in a process owning the whole GPU."""
from pathlib import Path
import json
import sys

import torch
from transformers import AutoProcessor, DynamicCache

from tests.core.test_qwen3_5_vision_encoder import _make_hf_inputs
from .comparison import distances
from .qwen4_reference import load_transformers
from .qwen4_forward import trust_checkpoint_processor


@torch.inference_mode()
def generate_reference(path, output, plain_ids):
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=trust_checkpoint_processor(path))
    one = _make_hf_inputs(processor, 1)
    two = _make_hf_inputs(processor, 2)
    question = [{"role": "user", "content": "How many unique colours are there on the previous image?"}]
    text = processor.apply_chat_template(
        question,
        add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt")
    second = _make_hf_inputs(processor, 1, text="What is the difference?")
    model = load_transformers(path)
    data = dict(one=dict(one), two=dict(two), follow_up_1=dict(text), follow_up_2=dict(second))
    data["plain_ids"] = torch.tensor(plain_ids)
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
    # HF's automatic cached continuation assumes text positions. Obtain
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
    # The chat boundary can predict a single token almost exactly.
    # Measure the same image-conditioned history inside a lexical answer as well.
    generation = processor.apply_chat_template(question, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt")["input_ids"]
    n = text["input_ids"].shape[1]
    assert torch.equal(generation[:, :n], text["input_ids"])
    tokenizer = processor.tokenizer
    stem = tokenizer.encode("The image contains a", add_special_tokens=False)
    prefix = torch.cat((generation[:, n:], torch.tensor([stem])), dim=1)
    teacher = tokenizer.encode(" smooth horizontal gradient from green to magenta with many intermediate colours.",
                               add_special_tokens=False)
    assert len(teacher) >= 8
    data["answer_prefix"] = {"input_ids": prefix}
    data["answer_teacher"] = teacher
    cache = DynamicCache(config=model.config)
    start = 0
    for turn in (one, text):
        args = {k: v.cuda() for k, v in turn.items() if k != "attention_mask"}
        stop = start + args["input_ids"].shape[1]
        model(**args, position_ids=positions[:, :, start:stop], use_cache=True,
              past_key_values=cache, logits_to_keep=1)
        start = stop
    next_pos = int(positions[:, :, :start].max()) + 1
    answer = []
    for input_ids in (prefix, *[torch.tensor([[token]]) for token in teacher]):
        length = input_ids.shape[1]
        pos = torch.arange(next_pos, next_pos + length, device="cuda").expand(3, 1, -1)
        row = model(input_ids=input_ids.cuda(), position_ids=pos, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        answer.append(row.logits[0, -1].float().cpu())
        next_pos += length
    data["answer_logits"] = torch.stack(answer)

    # Measure HF's own sensitivity to batch size on the same first image turn.
    # Identical copies need no padding and keep the token history fixed.
    data["one_batch_tv"] = {}
    for copies in (2, 3):
        batch = {k: v.repeat(copies, 1) for k, v in inp.items() if k != "attention_mask"}
        pos = data["one_positions"].cuda()[:, None].repeat(1, copies, 1)
        row = model(**batch, position_ids=pos, use_cache=True, logits_to_keep=1)
        tv, _, _ = distances(row.logits[0, -1].float().cpu(), data["first"])
        data["one_batch_tv"][copies] = tv.item()

    # Match the token count of each mixed prefill. Causality keeps the repeated
    # suffix out of the prediction at the end of the original text prompt.
    plain = data["plain_ids"].cuda()
    last = torch.tensor([len(plain) - 1], device=plain.device)
    batch_tokens = len(plain) + one["input_ids"].numel()
    data["plain_batch_l2"] = {}
    for total in (batch_tokens, batch_tokens + two["input_ids"].numel()):
        tokens = plain.repeat(total // len(plain) + 1)[:total]
        row = model(input_ids=tokens[None], use_cache=True, logits_to_keep=last)
        _, l2, _ = distances(row.logits[0, 0].float().cpu(), data["plain_logits"])
        data["plain_batch_l2"][total] = l2.item()

    tower = model.model.visual.float()
    data["tower_fp32"] = tower(inp["pixel_values"].float(), grid_thw=inp["image_grid_thw"]).pooler_output.cpu()
    torch.save(data, output)


if __name__ == "__main__":
    generate_reference(sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3]))
