"""Compile one masked varlen attention sequence per recorded KV-block version.

The plan contains indices and positions only.  Its tensors can be reused across
layers and forwards without retaining activations or model weights.
"""

from dataclasses import dataclass
from typing import Literal, NamedTuple

import torch

from minisgl.training.trace import Trace

_Position = int | tuple[int, int, int]


class _Read(NamedTuple):
    query: int
    start: int
    end: int
    position: _Position


class PackedVersion(NamedTuple):
    """CPU offsets for looking up a recorded block version in the packed tensors."""

    first_query: int  # Reads of this version are packed in encounter order.
    key_offset: int  # Add to a block-local token index to obtain its packed K row.


@dataclass(frozen=True)
class FlashAttentionPlan:
    q_indices: torch.Tensor
    q_positions: torch.Tensor
    q_starts: torch.Tensor
    q_ends: torch.Tensor
    k_indices: torch.Tensor
    k_positions: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int
    merge_indptr: torch.Tensor
    merge_indices: torch.Tensor
    num_queries: int
    mask_kind: Literal["full", "causal", "custom"]
    versions: dict[int, PackedVersion]


@torch.inference_mode(False)
def build_flash_attention_plan(replay: Trace, device: torch.device | str) -> FlashAttentionPlan:
    """Return packed FA tasks and CSR indices for merging their query outputs.

    Query/key indices address the same packed token order as ``replay.reads``.
    Each version's referenced key span is packed once. ``q_starts``/``q_ends``
    describe each read in that sequence's local key coordinates. Repeated reads
    remain separate query rows, including their individual RoPE positions.
    ``merge_indices`` address partial outputs along the packed query axis.
    """
    replay._prepare()
    device = torch.device(device)
    num_queries = len(replay.reads)
    merge_rows: list[list[int]] = [[] for _ in range(num_queries)]
    rope_positions = None if replay.rope_positions is None else replay.rope_positions.detach().cpu()
    grouped: dict[int, list[_Read]] = {}
    for row, view in enumerate(replay.reads):
        for version, left, right, query_position in view:
            if left < 0 or right <= left:
                raise ValueError("Flash attention reads must have a nonempty key range")
            grouped.setdefault(version, []).append(_Read(row, left, right, query_position))

    q_indices: list[int] = []
    q_positions: list[_Position] = []
    q_starts: list[int] = []
    q_ends: list[int] = []
    k_indices: list[int] = []
    k_positions: list[int | list[int]] = []
    cu_q, cu_k = [0], [0]
    versions: dict[int, PackedVersion] = {}
    max_q = max_k = 0
    all_sequences_full, all_sequences_causal = True, True
    for version, reads in grouped.items():
        left, right = min(read.start for read in reads), max(read.end for read in reads)
        versions[version] = PackedVersion(len(q_indices), len(k_indices) - left)
        query_count, key_count = len(reads), right - left
        for local_row, (row, start, end, position) in enumerate(reads):
            merge_rows[row].append(len(q_indices))
            q_indices.append(row)
            q_positions.append(position)
            q_starts.append(start - left)
            q_ends.append(end - left)
            all_sequences_full &= start == left and end == right
            # FA4 aligns a rectangular causal mask to its bottom-right corner.
            # Every packed sequence must match before dropping the custom mask.
            causal_key_end = min(key_count, max(0, key_count - query_count + local_row + 1))
            all_sequences_causal &= start == left and end - left == causal_key_end
        key_start = len(k_indices)
        if rope_positions is None:
            for start, end, _ in replay.compute_source_spans(version, left, right):
                k_indices.extend(range(start, end))
            k_positions.extend(range(left, right))
        else:
            for start, end, _, shift in replay.compute_source_spans(
                version, left, right, with_rope=True
            ):
                k_indices.extend(range(start, end))
                k_positions.extend((rope_positions[start:end] + shift).tolist())
        key_count = len(k_indices) - key_start
        if key_count != right - left:
            raise ValueError("A replay read does not resolve to its recorded key count")
        cu_q.append(len(q_indices))
        cu_k.append(len(k_indices))
        max_q = max(max_q, len(reads))
        max_k = max(max_k, key_count)
    if max(cu_q[-1], cu_k[-1]) > torch.iinfo(torch.int32).max:
        raise ValueError("Packed attention lengths exceed the int32 varlen limit")
    merge_indptr, merge_indices = [0], []
    for partials in merge_rows:
        if not partials:
            raise ValueError("Every replay query must have at least one attention read")
        merge_indices.extend(partials)
        merge_indptr.append(len(merge_indices))
    mask_kind: Literal["full", "causal", "custom"] = "custom"
    if all_sequences_full:
        mask_kind = "full"
    elif all_sequences_causal:
        mask_kind = "causal"
    return FlashAttentionPlan(
        q_indices=torch.tensor(q_indices, dtype=torch.long, device=device),
        q_positions=torch.tensor(q_positions, dtype=torch.long, device=device),
        q_starts=torch.tensor(q_starts, dtype=torch.int32, device=device),
        q_ends=torch.tensor(q_ends, dtype=torch.int32, device=device),
        k_indices=torch.tensor(k_indices, dtype=torch.long, device=device),
        k_positions=torch.tensor(k_positions, dtype=torch.long, device=device),
        cu_q=torch.tensor(cu_q, dtype=torch.int32, device=device),
        cu_k=torch.tensor(cu_k, dtype=torch.int32, device=device),
        max_q=max_q,
        max_k=max_k,
        merge_indptr=torch.tensor(merge_indptr, dtype=torch.int32, device=device),
        merge_indices=torch.tensor(merge_indices, dtype=torch.int32, device=device),
        num_queries=num_queries,
        mask_kind=mask_kind,
        versions=versions,
    )
