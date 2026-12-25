from collections.abc import Sequence

import torch

from .trace import Trace


def rotate(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: Sequence[int] | None = None,
    *,
    native_precision: bool = False,
) -> torch.Tensor:
    """Apply partial RoPE, with functional axis selection for compiled mRoPE."""
    if positions.ndim == 2:
        if mrope_section is None:
            raise ValueError("Three-axis positions require an mRoPE model")
        # Keep the static axis map out of fused CUDA integer arithmetic: the
        # pinned compiler can select the wrong axis in the second rotary half.
        axes = torch.tensor(
            [
                i % 3 if i % 3 and i < mrope_section[i % 3] * 3 else 0
                for i in range(inv_freq.numel())
            ],
            dtype=torch.long,
            device=positions.device,
        )
        angles = positions.float()[:, axes] * inv_freq.float()
    else:
        angles = positions.float()[:, None] * inv_freq.float()[None, :]
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    width = 2 * inv_freq.numel()
    # Qwen4 rounds the rotary factors and both products to the input dtype.
    if native_precision:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    left, right = x[..., :width].to(cos.dtype).chunk(2, dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), -1)
    return torch.cat((rotated.to(x.dtype), x[..., width:]), -1)


class MropeLayout:
    """Block coordinate frames, independent of token-count visibility."""

    def __init__(self, trace: Trace) -> None:
        self.batches = {batch.step: batch for batch in trace.batches}
        self.spans: dict[int, int] = {}
        self.keys: list[list[int]] = []
        self.queries: list[list[tuple[int, int, int]]] = []
        self.copy_offsets: list[list[int]] = []

    def replace(self, block: int, refs: Sequence[tuple[int, int]] = ()) -> None:
        offsets, span = [], 0
        for source, length in refs:
            if length:
                offsets.append(span)
            span += self.spans.get(source, 0)
        self.copy_offsets.append(offsets)
        self.spans[block] = span

    def begin_step(self, step: int) -> None:
        batch = self.batches[step]
        writers = {request.write_to for request in batch.requests}
        new_spans = {}
        for request in batch.requests:
            size = len(request.input_ids)
            span = self.spans.get(request.write_to, 0)
            if request.write_span is not None and request.write_span != span:
                raise ValueError("Recorded write span disagrees with the cache history")
            spans = [self.spans.get(block, 0) for block, _ in request.cache_view]
            if request.cache_spans is not None and tuple(spans) != request.cache_spans:
                raise ValueError("Recorded cache spans disagree with the cache history")
            if request.mrope_positions is None:
                if request.pixel_values is not None:
                    raise ValueError("Image requests require recorded mRoPE positions")
                positions = torch.arange(span, span + size).expand(3, -1)
            else:
                positions = request.mrope_positions.to_tensor()
                if (
                    positions.shape != (3, size)
                    or positions.dtype not in (torch.int32, torch.int64)
                    or (positions < 0).any()
                ):
                    raise ValueError(
                        "mRoPE positions must be nonnegative integer coordinates [3, N]"
                    )
            if batch.kind == "prefill":
                if not request.cache_view or request.cache_view[-1][0] != request.write_to:
                    raise ValueError("Prefill must end its cache view with the write block")
                total = sum(spans[:-1])
            else:
                if size != 1 or not (positions == span).all():
                    raise ValueError("Decode requires one token at the current mRoPE span")
                spans = [
                    value + int(block in writers)
                    for (block, _), value in zip(request.cache_view, spans, strict=True)
                ]
                total = sum(spans)
            for offset, position in enumerate(positions.T.tolist()):
                queries, prefix = [], 0
                for index, ((block, length), value) in enumerate(
                    zip(request.cache_view, spans, strict=True)
                ):
                    if batch.kind == "decode":
                        length += int(block in writers)
                        query = (total - prefix - 1,) * 3
                    elif index == len(spans) - 1:
                        length += offset + 1
                        query = tuple(position)
                    else:
                        query = tuple(p + total - prefix for p in position)
                    if length:
                        queries.append(query)
                    prefix += value
                if request.write_to not in {block for block, _ in request.cache_view}:
                    queries.append(tuple(position))
                self.keys.append(position)
                self.queries.append(queries)
            new_spans[request.write_to] = max(span, int(positions.max()) + 1)
        self.spans.update(new_spans)
