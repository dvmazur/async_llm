from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .trace import Trace

if TYPE_CHECKING:
    from transformers.cache_utils import Cache

COPY_LIMIT = 64


class ChunkLevel(NamedTuple):
    rows: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    offsets: torch.Tensor
    splits: torch.Tensor
    tiles: torch.Tensor


class ChunkPlan(NamedTuple):
    sources: torch.Tensor
    gather: torch.Tensor
    bounds: torch.Tensor
    segments: torch.Tensor
    full: torch.Tensor
    leaves: torch.Tensor
    levels: list[ChunkLevel]


def _chunk_level(
    level: list[tuple[int, int, int, bool]], starts: dict[int, int], device: torch.device
) -> ChunkLevel:
    from .gdn_kernel import CHUNK, QUERIES

    reads = sorted(
        (
            (starts[version] + length - 1) // CHUNK,
            terminal,
            (starts[version] + length - 1) % CHUNK + 1,
            row,
        )
        for version, length, row, terminal in level
    )
    chunks, terminals, positions, rows = zip(*reads)
    targets: list[int] = []
    offsets: list[int] = [0]
    splits: list[int] = []
    tiles: list[tuple[int, int, int, int]] = []
    for chunk, group in groupby(zip(chunks, terminals), key=lambda read: read[0]):
        kinds = [terminal for _, terminal in group]
        targets.append(chunk)
        splits.append(offsets[-1] + kinds.count(False))
        offsets.append(offsets[-1] + len(kinds))
        tiles += [
            (chunk, start, min(start + QUERIES, offsets[-1]), int(start >= splits[-1]))
            for start in range(offsets[-2], offsets[-1], QUERIES)
        ]

    def tensor(values: Sequence[Any], dtype: torch.dtype = torch.int32) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    return ChunkLevel(
        tensor(rows, torch.long),
        tensor(positions),
        tensor(targets),
        tensor(offsets),
        tensor(splits),
        tensor(tiles),
    )


def _pack(items: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    from .gdn_kernel import CHUNK

    bins: list[list[tuple[int, int]]] = []
    rooms: list[int] = []
    for version, length in items:
        index = next((i for i, room in enumerate(rooms) if room >= length), len(bins))
        if index == len(bins):
            bins.append([])
            rooms.append(CHUNK)
        bins[index].append((version, length))
        rooms[index] -= length
    return bins


@dataclass
class GDNReplay:
    conv_sources: torch.Tensor
    levels: list[torch.Tensor]
    reads: torch.Tensor
    segment_size: int = 8
    read_mode: str = "expanded"
    cache_reused: bool = True
    read_backend: str = "torch"
    views: tuple = ()
    homes: tuple = ()
    versions: tuple = ()
    tape_dtype: torch.dtype | None = None
    precision: str = "auto"
    inverse_dtype: torch.dtype | None = None
    heads_per_pass: int = 0

    @cached_property
    @torch.inference_mode(False)
    def chunk_plan(self) -> ChunkPlan:
        from .gdn_kernel import CHUNK

        n, device = len(self.reads), self.reads.device
        if len(self.views) != n:
            raise ValueError("Triton GDN reads need block views from GDNReplay.from_trace")
        leaves: list[int] = []
        levels: list[list[tuple[int, int, int, bool]]] = [[]]
        for row, (entries, merged) in enumerate(self.views):
            if merged:
                version, length = self.homes[row]
                levels[0].append((version, length + 1, row, not entries))
            else:
                leaves.append(row)
            for level, (version, length) in enumerate(reversed(entries), 1):
                if level == len(levels):
                    levels.append([])
                levels[level].append((version, length, row, level == len(entries)))
        lengths: Counter[int] = Counter()
        for version, length, _, _ in (read for level in levels for read in level):
            lengths[version] = max(lengths[version], length)
        needed = {version for level in levels for version, _, _, terminal in level if not terminal}
        long = [[item] for item in sorted(lengths.items()) if item[1] > CHUNK]
        short = sorted(
            ((version, length) for version, length in lengths.items() if length <= CHUNK),
            key=lambda item: (-item[1], item[0]),
        )
        bins = _pack(short)
        split = [
            *_pack([item for item in short if item[0] in needed]),
            *_pack([item for item in short if item[0] not in needed]),
        ]
        if len(split) <= len(bins):
            bins = split
        starts: dict[int, int] = {}
        sources: list[int] = []
        segments: list[int] = []
        full: list[int] = []
        bounds = [0]
        for group in (*long, *bins):
            for version, length in group:
                starts[version] = len(sources)
                segments += [len(sources) % CHUNK] * length
                sources += self.versions[version][:length]
            segments += [len(sources) % CHUNK] * (-len(sources) % CHUNK)
            sources += [n] * (-len(sources) % CHUNK)
            bounds.append(len(sources) // CHUNK)
            count = bounds[-1] - bounds[-2]
            full += [int(any(version in needed for version, _ in group))] * count
        slots: list[list[int]] = [[] for _ in range(n)]
        for slot, source in enumerate(sources):
            if source < n:
                slots[source].append(slot)
        width = max(map(len, slots))
        gather = [group + [len(sources)] * (width - len(group)) for group in slots]
        return ChunkPlan(
            torch.tensor(sources, dtype=torch.long, device=device),
            torch.tensor(gather, dtype=torch.long, device=device),
            torch.tensor(bounds, dtype=torch.int32, device=device),
            torch.tensor(segments, dtype=torch.int32, device=device),
            torch.tensor(full, dtype=torch.int32, device=device),
            torch.tensor(leaves, dtype=torch.long, device=device),
            [_chunk_level(level, starts, device) for level in levels if level],
        )

    @cached_property
    @torch.inference_mode(False)
    def read_paths(self) -> torch.Tensor:
        reads = self.partitions[1]
        paths = torch.zeros(len(self.reads), len(reads), 2, dtype=torch.long)
        for depth, groups in enumerate(reads):
            for kind, (rows, indices) in enumerate(groups, 1):
                paths[rows.cpu(), depth, 0] = kind
                paths[rows.cpu(), depth, 1] = indices.cpu()
        return paths.to(self.reads.device)

    @cached_property
    @torch.inference_mode(False)
    def partitions(
        self,
    ) -> tuple[
        list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]],
        list[list[tuple[torch.Tensor, torch.Tensor]]],
        torch.Tensor,
        tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor],
    ]:
        n, device = len(self.reads), self.reads.device
        if self.segment_size < 1:
            raise ValueError("Segment size must be positive")
        if self.read_mode not in {"expanded", "factorized"}:
            raise ValueError("Read mode must be expanded or factorized")

        def tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        children = [level.cpu().tolist() for level in self.levels]
        pairs = [pair for level in children for pair in level]
        segments = [()] + [(i,) for i in range(n)]
        for left, right in pairs:
            if left <= 0 or right <= 0:
                raise ValueError("Summary children must be nonempty")
            a, b = segments[left], segments[right]
            segments.append(
                a + b
                if a is not None and b is not None and len(a) + len(b) <= self.segment_size
                else None
            )
        retained = [i for i in range(n + 1, len(segments)) if segments[i] is None]
        uses = Counter()
        for node in retained:
            for i in pairs[node - n - 1]:
                uses[i] += 1
                if self.cache_reused and uses[i] == 3 and i > n and segments[i] is not None:
                    retained.append(i)
        dense = {i: row for row, i in enumerate(retained)}
        cached = {
            i: len(dense) + row
            for row, i in enumerate(
                sorted(i for i, count in uses.items() if self.cache_reused and i <= n and count > 2)
            )
        }
        table = {**dense, **cached}

        def child(node):
            if node in table:
                return 0, table[node]
            rows = segments[node]
            return len(rows), rows[0] if len(rows) == 1 else rows

        levels, start = [], n + 1
        for level in children:
            groups = {}
            for row, (left, right) in enumerate(level, start):
                if row in dense:
                    left_size, left = child(left)
                    right_size, right = child(right)
                    groups.setdefault((left_size, right_size), []).append((dense[row], left, right))
            for kinds, rows in groups.items():
                levels.append((*kinds, *(tensor(values) for values in zip(*rows))))
            start += len(level)
        reads = []
        paths = []
        short = {}
        for path in self.reads.cpu().tolist():
            expanded = []
            for node in path:
                if node in dense:
                    expanded.append((0, dense[node]))
                elif node > n and self.read_mode == "factorized":
                    if node not in short:
                        short[node] = len(short)
                    expanded.append((2, short[node]))
                elif node:
                    expanded.extend((1, row) for row in reversed(segments[node]))
            paths.append(expanded)
        for depth in range(max(1, max(map(len, paths)))):
            groups = []
            for kind in (1, 0, 2):
                pairs = [
                    (row, path[depth][1])
                    for row, path in enumerate(paths)
                    if depth < len(path) and path[depth][0] == kind
                ]
                groups.append(
                    (
                        tensor([row for row, _ in pairs]),
                        tensor([i for _, i in pairs]),
                    )
                )
            reads.append(groups)
        width = max((len(segments[node]) for node in short), default=0)
        lookup, groups, cursor = [[0] * width for _ in short], {}, 1
        for node, row in short.items():
            sources = segments[node]
            columns = tuple(range(cursor, cursor + len(sources)))
            lookup[row][: len(sources)] = columns
            groups.setdefault(len(sources), []).append((row, columns, sources))
            cursor += len(sources)
        factors = [tuple(tensor(values) for values in zip(*rows)) for rows in groups.values()]
        return (
            levels,
            reads,
            tensor([i - 1 for i in cached]),
            (factors, tensor(lookup).reshape(len(short), width)),
        )

    @classmethod
    @torch.inference_mode(False)
    def from_trace(
        cls,
        trace: Trace,
        order: Sequence[int] | torch.Tensor,
        device: torch.device | str = "cpu",
        conv_kernel_size: int = 4,
        segment_size: int = 8,
        read_mode: str = "expanded",
        cache_reused: bool = True,
        read_backend: str = "torch",
        tape_dtype: torch.dtype | None = None,
        precision: str = "auto",
        inverse_dtype: torch.dtype | None = None,
        heads_per_pass: int = 0,
    ) -> GDNReplay:
        """Compile shared snapshot summaries and original convolution windows."""
        if read_backend not in {"torch", "triton"}:
            raise ValueError("Read backend must be torch or triton")
        tokens = trace.tokens
        n = len(tokens)
        order = torch.as_tensor(order).cpu().tolist()
        if not n or sorted(order) != list(range(n)) or conv_kernel_size < 1:
            raise ValueError("Expected a nonempty trace, a token permutation, and positive width")
        inverse = {row: packed for packed, row in enumerate(order)}
        nodes, intern, heights = [], {}, [0] * (n + 1)

        def join(left, right):
            if not left or not right:
                return left or right
            pair = (left, right)
            if pair not in intern:
                intern[pair] = n + 1 + len(nodes)
                nodes.append(pair)
                heights.append(max(heights[left], heights[right]) + 1)
            return intern[pair]

        def append(forest, node):
            forest = list(forest)
            while forest and heights[forest[-1]] == heights[node]:
                node = join(forest.pop(), node)
            return (*forest, node)

        def summarize(forest):
            root = 0
            for node in forest:
                root = join(root, node)
            return root

        # Each block holds (token count, summary forest, raw-QKV convolution tail).
        empty = (0, (), (-1,) * conv_kernel_size)
        blocks, windows, paths = {}, [None] * n, [None] * n
        scan = read_backend == "triton"
        live, versions, views, homes = {}, [], [None] * n, [None] * n
        copied = 0
        update_index = 0
        for step, rows in groupby(enumerate(tokens), key=lambda x: x[1].step):
            rows = list(rows)
            while update_index < len(trace.updates) and trace.updates[update_index].step <= step:
                update = trace.updates[update_index]
                count, forest, tail = empty
                root = 0
                for block, length in update.refs:
                    state = blocks.get(block, empty)
                    if block < 0 or length < 0 or length != state[0]:
                        raise ValueError("Mutation must reference a live block snapshot")
                    count += length
                    root = join(root, summarize(state[1]))
                    if length:
                        tail = state[2]
                forest = (root,) if root else ()
                blocks[update.block] = (count, forest, tail)
                if scan:
                    refs = [(block, length) for block, length in update.refs if length]
                    extended = int(
                        bool(refs)
                        and refs[0][0] == update.block
                        and refs[0][1] == len(versions[live[update.block]])
                    )
                    copies = [
                        source for block, _ in refs[extended:] for source in versions[live[block]]
                    ]
                    copied += len(copies)
                    if copied > COPY_LIMIT * n:
                        raise NotImplementedError(
                            f"Triton GDN replay would rescan {copied} copied history tokens "
                            f"for {n} tokens; use gdn_read_backend='torch' for this trace"
                        )
                    if extended:
                        versions[live[update.block]].extend(copies)
                    else:
                        versions.append(copies)
                        live[update.block] = len(versions) - 1
                update_index += 1
            kinds = {token.kind for _, token in rows}
            if len(kinds) != 1 or not kinds <= {"prefill", "decode"}:
                raise ValueError("A step must contain either prefills or decodes")
            decode = rows[0][1].kind == "decode"
            written = {token.block for _, token in rows}
            if decode and len(written) != len(rows):
                raise ValueError("Decode needs one writer per block")
            before = {block: blocks.get(block, empty) for _, t in rows for block, _ in t.view}
            pending = {}
            for row, token in rows:
                count, forest, _ = blocks.get(token.block, empty)
                if count != token.position:
                    raise ValueError("Token position does not match the live block")
                path, tail, seen = [], empty[2], []
                for block, length in token.view:
                    length -= int(block in written) if decode else int(block == token.block)
                    read_blocks = blocks if not decode and block == token.block else before
                    state = read_blocks.get(block, empty)
                    if length != state[0]:
                        raise ValueError("GDN view must reference the block's pre-update prefix")
                    path.extend(state[1])
                    seen.append((block, length))
                    if length:
                        tail = state[2]
                if scan:
                    if token.block not in live:
                        live[token.block] = len(versions)
                        versions.append([])
                    own = live[token.block]
                    merged = bool(seen) and seen[-1] == (token.block, count)
                    views[row] = (
                        tuple(
                            (live[block], length)
                            for block, length in seen[: len(seen) - merged]
                            if length
                        ),
                        merged,
                    )
                    homes[row] = (own, count)
                    versions[own].append(inverse[row])
                leaf = inverse[row] + 1
                windows[row] = (*tail[1:], row)
                paths[row] = (*path, leaf)
                state = (count + 1, append(forest, leaf), windows[row])
                if decode:
                    pending[token.block] = state
                else:
                    blocks[token.block] = state
            blocks.update(pending)

        remap = {i: i for i in range(n + 1)}
        levels = []
        groups = {}
        for i in range(n + 1, len(heights)):
            groups.setdefault(heights[i], []).append(i)
        for height in sorted(groups):
            group = groups[height]
            levels.append(
                torch.tensor(
                    [[remap[a], remap[b]] for i in group for a, b in [nodes[i - n - 1]]],
                    device=device,
                )
            )
            for i in group:
                remap[i] = len(remap)
        depth = max(map(len, paths))
        reads = [[remap[i] for i in reversed(paths[row])] for row in order]
        reads = [path + [0] * (depth - len(path)) for path in reads]
        conv = [[inverse[i] if i >= 0 else -1 for i in windows[row]] for row in order]
        return cls(
            torch.tensor(conv, device=device),
            levels,
            torch.tensor(reads, device=device),
            segment_size,
            read_mode,
            cache_reused,
            read_backend,
            tuple(views[row] for row in order) if scan else (),
            tuple(homes[row] for row in order) if scan else (),
            tuple(map(tuple, versions)),
            tape_dtype,
            precision,
            inverse_dtype,
            heads_per_pass,
        )


def _segment_factors(
    key: torch.Tensor, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """HF-style triangular summary with products preserving zero-decay gradients."""
    key, value, alpha, beta = (x.transpose(1, 2) for x in (key, value, alpha, beta))
    positions = torch.arange(key.shape[-2], device=key.device)
    lower = positions[:, None] > positions[None, :]
    decay = torch.where(lower, alpha.unsqueeze(-1), 1).cumprod(-2)
    prefix = alpha.cumprod(-1)
    system = ((beta.unsqueeze(-1) * key) @ key.transpose(-1, -2)) * decay
    rhs = beta.unsqueeze(-1) * torch.cat((value, prefix.unsqueeze(-1) * key), -1)
    solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    values, keys = solved.split((value.shape[-1], key.shape[-1]), -1)
    tail = decay[..., -1, :, None] * key
    return prefix[..., -1], -keys.transpose(1, 2), values.transpose(1, 2), tail.transpose(1, 2)


def _segment_matrices(
    key: torch.Tensor, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scale, u, z, w = _segment_factors(key, value, alpha, beta)
    identity = torch.eye(key.shape[-1], dtype=key.dtype, device=key.device)
    w = w.transpose(1, 2)
    return scale[..., None, None] * identity + u.permute(0, 2, 3, 1) @ w, z.permute(0, 2, 3, 1) @ w


class _Delta(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        replay: GDNReplay,
        save: bool,
    ) -> torch.Tensor:
        n, heads, dk = key.shape
        dv = value.shape[-1]
        levels, reads, cached, (factors, lookup) = replay.partitions
        total = sum(len(level[2]) for level in levels) + len(cached)
        a = key.new_empty(total, heads, dk, dk)
        b = value.new_empty(total, heads, dv, dk)
        identity = torch.eye(dk, dtype=key.dtype, device=key.device) if total else None

        def matrices(indices, leaf):
            if not leaf:
                return a[indices], b[indices]
            if leaf > 1:
                return _segment_matrices(*(x[indices] for x in (key, value, alpha, beta)))
            k, v = key[indices], value[indices]
            al, be = alpha[indices, :, None, None], beta[indices, :, None, None]
            return (
                al * (identity - be * k[..., :, None] * k[..., None, :]),
                be * v[..., :, None] * k[..., None, :],
            )

        if len(cached):
            a[-len(cached) :], b[-len(cached) :] = matrices(cached, True)
        for left_leaf, right_leaf, parents, left, right in levels:
            al, bl = matrices(left, left_leaf)
            ar, br = matrices(right, right_leaf)
            a[parents] = al @ ar
            b[parents] = bl @ ar + br
            del al, bl, ar, br
        columns = sum(sources.numel() for _, _, sources in factors) + bool(factors)
        scale = alpha.new_empty(len(lookup), heads)
        fu = key.new_zeros(columns, heads, dk)
        fz = value.new_zeros(columns, heads, dv)
        fw = torch.zeros_like(fu)
        for rows, columns, sources in factors:
            ss, uu, zz, ww = _segment_factors(*(x[sources] for x in (key, value, alpha, beta)))
            scale[rows], fu[columns], fz[columns], fw[columns] = ss, uu, zz, ww
            del ss, uu, zz, ww
        if replay.read_backend == "triton":
            from .gdn_kernel import read_paths

            output, vectors = read_paths(
                query,
                key,
                value,
                alpha,
                beta,
                a,
                b,
                scale,
                fu,
                fz,
                fw,
                lookup,
                replay.read_paths,
                save,
            )
        else:
            r = query * dk**-0.5
            output = torch.zeros_like(value)
            vectors = []
            for (rows, indices), (dense_rows, dense_indices), (short_rows, short_indices) in reads:
                if save:
                    vectors.append(r)
                next_r = r.clone()
                if len(rows):
                    k, v = key[indices], value[indices]
                    al, be = alpha[indices, :, None], beta[indices, :, None]
                    kr = (k * r[rows]).sum(-1, keepdim=True)
                    output[rows] += be * v * kr
                    next_r[rows] = al * (r[rows] - be * k * kr)
                if len(dense_rows):
                    rr = r[dense_rows, ..., None]
                    output[dense_rows] += (b[dense_indices] @ rr).squeeze(-1)
                    next_r[dense_rows] = (a[dense_indices] @ rr).squeeze(-1)
                if len(short_rows):
                    columns = lookup[short_indices]
                    rr = r[short_rows]
                    s = (fw[columns] * rr[:, None]).sum(-1)
                    output[short_rows] += (fz[columns] * s[..., None]).sum(1)
                    next_r[short_rows] = scale[short_indices, :, None] * rr + (
                        fu[columns] * s[..., None]
                    ).sum(1)
                    del rr, s
                r = next_r
            vectors = torch.stack(vectors) if save else None
        if save:
            ctx.save_for_backward(
                key,
                value,
                alpha,
                beta,
                a,
                b,
                vectors,
                cached,
                scale,
                fu,
                fz,
                fw,
                lookup,
                *(indices for level in levels for indices in level[2:]),
                *(indices for group in factors for indices in group),
                *(indices for groups in reads for group in groups for indices in group),
            )
            ctx.level_kinds = [(left, right) for left, right, *_ in levels]
            ctx.factor_groups = len(factors)
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError("GDN replay supports first-order gradients only")
        with torch.autocast(grad_output.device.type, enabled=False):
            return _Delta._backward(ctx, grad_output)

    @staticmethod
    def _backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        key, value, alpha, beta, a, b, vectors, cached, scale, fu, fz, fw, lookup, *indices = (
            ctx.saved_tensors
        )
        indices = iter(indices)
        levels = [
            (left, right, next(indices), next(indices), next(indices))
            for left, right in ctx.level_kinds
        ]
        factors = [(next(indices), next(indices), next(indices)) for _ in range(ctx.factor_groups)]
        reads = [
            ((rows, ids), (dense_rows, dense_ids), (short_rows, short_ids))
            for rows, ids, dense_rows, dense_ids, short_rows, short_ids in zip(*([indices] * 6))
        ]
        da, db = torch.zeros_like(a), torch.zeros_like(b)
        ds, du, dz, dw = map(torch.zeros_like, (scale, fu, fz, fw))
        grad_key, grad_value, grad_alpha, grad_beta = map(
            torch.zeros_like, (key, value, alpha, beta)
        )
        dr = torch.zeros_like(vectors[0])
        for depth in range(len(reads) - 1, -1, -1):
            (rows, indices), (dense_rows, dense_indices), (short_rows, short_indices) = reads[depth]
            r = vectors[depth]
            next_dr = dr.clone()
            if len(rows):
                k, v, rr, u, g = key[indices], value[indices], r[rows], dr[rows], grad_output[rows]
                al, be = alpha[indices, :, None], beta[indices, :, None]
                kr, uk, gv = ((x * y).sum(-1, keepdim=True) for x, y in ((k, rr), (u, k), (g, v)))
                grad_value.index_add_(0, indices, be * kr * g)
                grad_alpha.index_add_(0, indices, (u * (rr - be * k * kr)).sum(-1))
                grad_beta.index_add_(0, indices, (kr * (gv - al * uk)).squeeze(-1))
                grad_key.index_add_(0, indices, be * ((gv - al * uk) * rr - al * kr * u))
                next_dr[rows] = al * u + be * (gv - al * uk) * k
            if len(dense_rows):
                rr, u, g = (x[dense_rows, ..., None] for x in (r, dr, grad_output))
                db.index_add_(0, dense_indices, g @ rr.transpose(-1, -2))
                da.index_add_(0, dense_indices, u @ rr.transpose(-1, -2))
                next_dr[dense_rows] = (
                    b[dense_indices].transpose(-1, -2) @ g + a[dense_indices].transpose(-1, -2) @ u
                ).squeeze(-1)
            if len(short_rows):
                columns = lookup[short_indices]
                rr, u, g = (x[short_rows] for x in (r, dr, grad_output))
                t = (fz[columns] * g[:, None]).sum(-1) + (fu[columns] * u[:, None]).sum(-1)
                w = fw[columns]
                s = (w * rr[:, None]).sum(-1)
                ds.index_add_(0, short_indices, (u * rr).sum(-1))
                du.index_add_(0, columns.flatten(), (u[:, None] * s[..., None]).flatten(0, 1))
                dz.index_add_(0, columns.flatten(), (g[:, None] * s[..., None]).flatten(0, 1))
                dw.index_add_(0, columns.flatten(), (rr[:, None] * t[..., None]).flatten(0, 1))
                next_dr[short_rows] = scale[short_indices, :, None] * u + (w * t[..., None]).sum(1)
                del rr, u, g, w, s, t
            dr = next_dr

        for rows, columns, sources in factors:
            with torch.enable_grad():
                inputs = tuple(
                    x[sources].detach().requires_grad_() for x in (key, value, alpha, beta)
                )
                gradients = torch.autograd.grad(
                    _segment_factors(*inputs),
                    inputs,
                    (ds[rows], du[columns], dz[columns], dw[columns]),
                )
            for target, gradient in zip((grad_key, grad_value, grad_alpha, grad_beta), gradients):
                target.index_add_(0, sources.flatten(), gradient.flatten(0, 1))
            del inputs, gradients, gradient
        del ds, du, dz, dw

        identity = torch.eye(key.shape[-1], dtype=key.dtype, device=key.device) if len(a) else None

        def matrices(indices, leaf):
            if not leaf:
                return a[indices], b[indices]
            if leaf > 1:
                return _segment_matrices(*(x[indices] for x in (key, value, alpha, beta)))
            k, v = key[indices], value[indices]
            al, be = alpha[indices, :, None, None], beta[indices, :, None, None]
            return (
                al * (identity - be * k[..., :, None] * k[..., None, :]),
                be * v[..., :, None] * k[..., None, :],
            )

        def accumulate(indices, leaf, ga, gb):
            if not leaf:
                da.index_add_(0, indices, ga)
                db.index_add_(0, indices, gb)
                return
            if leaf > 1:
                with torch.enable_grad():
                    inputs = tuple(
                        x[indices].detach().requires_grad_() for x in (key, value, alpha, beta)
                    )
                    gradients = torch.autograd.grad(_segment_matrices(*inputs), inputs, (ga, gb))
                for target, gradient in zip(
                    (grad_key, grad_value, grad_alpha, grad_beta), gradients
                ):
                    target.index_add_(0, indices.flatten(), gradient.flatten(0, 1))
                return
            k, v = key[indices], value[indices]
            al, be = alpha[indices], beta[indices]
            ak = (ga @ k.unsqueeze(-1)).squeeze(-1)
            bk = (gb @ k.unsqueeze(-1)).squeeze(-1)
            kak = (k * ak).sum(-1)
            grad_alpha.index_add_(0, indices, ga.diagonal(dim1=-2, dim2=-1).sum(-1) - be * kak)
            grad_beta.index_add_(0, indices, (v * bk).sum(-1) - al * kak)
            grad_key.index_add_(
                0,
                indices,
                -(al * be).unsqueeze(-1)
                * (ak + (ga.transpose(-1, -2) @ k.unsqueeze(-1)).squeeze(-1))
                + be.unsqueeze(-1) * (gb.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1),
            )
            grad_value.index_add_(0, indices, be.unsqueeze(-1) * bk)

        for left_leaf, right_leaf, parents, left, right in reversed(levels):
            ga, gb = da[parents], db[parents]
            ar, _ = matrices(right, right_leaf)
            del _
            accumulate(left, left_leaf, ga @ ar.transpose(-1, -2), gb @ ar.transpose(-1, -2))
            del ar
            al, bl = matrices(left, left_leaf)
            accumulate(right, right_leaf, al.transpose(-1, -2) @ ga + bl.transpose(-1, -2) @ gb, gb)
            del al, bl, ga, gb
        if len(cached):
            accumulate(cached, True, da[-len(cached) :], db[-len(cached) :])
        grad_query = dr * key.shape[-1] ** -0.5
        return grad_query, grad_key, grad_value, grad_alpha, grad_beta, None, None


def _slots(x: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
    return torch.cat((x, x.new_zeros(1, *x.shape[1:])))[sources].contiguous()


def _leaf_reads(leaf: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    leaf_r, leaf_key, leaf_value, leaf_alpha, leaf_beta = leaf
    score = (leaf_key * leaf_r).sum(-1, keepdim=True)
    return leaf_beta * leaf_value * score, leaf_alpha * (leaf_r - leaf_beta * leaf_key * score)


def _normalize_backward(
    unit: torch.Tensor, scale: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    return scale * (grad - unit * (unit * grad).sum(-1, keepdim=True))


def _overflows(*tensors: torch.Tensor) -> bool:
    peaks = [torch.linalg.vector_norm(x, float("inf")) for x in tensors if x.numel()]
    return bool(torch.stack(peaks).amax() > torch.finfo(torch.float16).max)


class _Chunk(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        plan: ChunkPlan,
        save: bool,
        tape: torch.dtype,
        inverse_tape: torch.dtype,
        dots: dict[str, str],
    ) -> torch.Tensor:
        from .gdn_kernel import chunk_read, chunk_states

        n, heads, dk = key.shape
        width = max(16, 1 << (dk - 1).bit_length())
        scales = tuple(torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (query, key))
        units = tuple(x * scale for x, scale in zip((query, key), scales, strict=True))
        key = F.pad(units[1], (0, width - dk))
        r = F.pad(units[0], (0, width - dk)) * dk**-0.5
        output = value.new_zeros(n, heads, value.shape[-1])
        leaf: tuple[torch.Tensor, ...] = ()
        if len(plan.leaves):
            leaf = tuple(x[plan.leaves] for x in (r, key, value, alpha[..., None], beta[..., None]))
            leaf_output, leaf_query = _leaf_reads(leaf)
            output.index_copy_(0, plan.leaves, leaf_output)
            r.index_copy_(0, plan.leaves, leaf_query)
        key, value, beta = (_slots(x, plan.sources) for x in (key, value, beta))
        alpha = torch.cat((alpha, alpha.new_ones(1, heads)))[plan.sources].contiguous()
        prefix, decay, w, u, inverse, state, new = chunk_states(
            key, value, alpha, beta, plan.bounds, plan.segments, plan.full, dots
        )
        queries = []
        for level in plan.levels:
            queries.append(r[level.rows].contiguous())
            out = chunk_read(
                queries[-1], level.positions, level.tiles, key, prefix, decay, state, new, dots
            )
            output.index_add_(0, level.rows, out[..., width:])
            r.index_copy_(0, level.rows, out[..., :width])
            del out
        del r, state, new
        if save:
            narrowed = [inverse] if inverse_tape == torch.float16 else []
            if tape == torch.float16 and _overflows(value, w, u, *queries[1:], *narrowed):
                warnings.warn("GDN tape exceeds the float16 range; saving this call in float32")
                tape = inverse_tape = torch.float32
            value, w, u, inverse = value.to(tape), w.to(tape), u.to(tape), inverse.to(inverse_tape)
            units = tuple(x.to(tape) for x in units)
            queries = [x.to(tape) for x in queries[1:]]
            ctx.save_for_backward(
                *units, *scales, *leaf, value, beta, alpha, w, u, inverse, *queries
            )
            ctx.plan, ctx.dk, ctx.width, ctx.tape, ctx.dots = plan, dk, width, tape, dots
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
        None,
        None,
    ]:
        if torch.is_grad_enabled():
            raise RuntimeError("GDN replay supports first-order gradients only")
        with torch.autocast(grad_output.device.type, enabled=False):
            return _Chunk._backward(ctx, grad_output)

    @staticmethod
    def _backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
        None,
        None,
    ]:
        from .gdn_kernel import (
            backward_dots,
            chunk_decay,
            chunk_read_backward,
            chunk_scan,
            chunk_scores,
            chunk_states_backward,
        )

        plan: ChunkPlan = ctx.plan
        dk, width, dots = ctx.dk, ctx.width, backward_dots(ctx.dots)
        unit_query, unit_key, query_scale, key_scale, *saved = ctx.saved_tensors
        leaf = saved[:5] if len(plan.leaves) else []
        value, beta, alpha, w, u, inverse, *queries = saved[len(leaf) :]
        key = _slots(F.pad(unit_key, (0, width - dk)), plan.sources)
        prefix, decay = chunk_decay(alpha, plan.segments)
        buffer = torch.float32 if ctx.tape == torch.float16 else ctx.tape
        state, new = chunk_scan(key, prefix, decay, w, u, plan.bounds, plan.full, buffer, dots)
        if plan.levels:
            r = F.pad(unit_query.float(), (0, width - dk)) * dk**-0.5
            if leaf:
                r.index_copy_(0, plan.leaves, _leaf_reads(leaf)[1])
            queries.insert(0, r[plan.levels[0].rows].contiguous())
            del r
        grad_output = grad_output.float()
        n, heads = len(grad_output), key.shape[1]
        grads = tuple(
            torch.zeros_like(x, dtype=torch.float32) for x in (state, new, key, prefix, decay)
        )
        grad_r = grad_output.new_zeros(n, heads, width)
        for level, query in zip(reversed(plan.levels), reversed(queries), strict=True):
            grad_r.index_copy_(
                0,
                level.rows,
                chunk_read_backward(
                    query,
                    chunk_scores(
                        query, level.positions, level.tiles, key, prefix, decay, state, new, dots
                    ),
                    torch.cat((grad_r[level.rows], grad_output[level.rows]), -1),
                    level.positions,
                    level.targets,
                    level.offsets,
                    level.splits,
                    key,
                    prefix,
                    decay,
                    state,
                    new,
                    grads,
                    dots,
                ),
            )
        slot_grads = chunk_states_backward(
            key,
            value,
            beta,
            prefix,
            decay,
            w,
            inverse,
            state,
            new,
            plan.bounds,
            plan.segments,
            plan.full,
            grads,
            dots,
        )
        del grads
        grad_key, grad_value, grad_alpha, grad_beta = (
            torch.cat((x, x.new_zeros(1, *x.shape[1:])))[plan.gather].sum(1) for x in slot_grads
        )
        del slot_grads
        if leaf:
            leaf_r, leaf_key, leaf_value, leaf_alpha, leaf_beta = leaf
            upper, grad = grad_r[plan.leaves], grad_output[plan.leaves]
            score = (leaf_key * leaf_r).sum(-1, keepdim=True)
            through = (upper * leaf_key).sum(-1, keepdim=True)
            mixed = (grad * leaf_value).sum(-1, keepdim=True) - leaf_alpha * through
            kept = leaf_r - leaf_beta * leaf_key * score
            grad_value.index_add_(0, plan.leaves, leaf_beta * score * grad)
            grad_alpha.index_add_(0, plan.leaves, (upper * kept).sum(-1))
            grad_beta.index_add_(0, plan.leaves, (score * mixed).squeeze(-1))
            grad_key.index_add_(
                0, plan.leaves, leaf_beta * (mixed * leaf_r - leaf_alpha * score * upper)
            )
            grad_r.index_copy_(0, plan.leaves, leaf_alpha * upper + leaf_beta * mixed * leaf_key)
        return (
            _normalize_backward(unit_query.float(), query_scale, grad_r[..., :dk] * dk**-0.5),
            _normalize_backward(unit_key.float(), key_scale, grad_key[..., :dk]),
            grad_value,
            grad_alpha,
            grad_beta,
            None,
            None,
            None,
            None,
            None,
        )


_TAPES = {
    "default": torch.float32,
    "tf32": torch.float16,
    "mixed": torch.float16,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
_INPUT_PRECISIONS = {torch.bfloat16: "bf16", torch.float16: "fp16"}


def _core_dtypes(
    precision: str, tape: torch.dtype | None, inverse: torch.dtype | None, inputs: torch.dtype
) -> tuple[str, torch.dtype, torch.dtype]:
    if precision == "auto":
        precision = _INPUT_PRECISIONS.get(inputs, "default")
    resolved = _TAPES.get(precision, torch.float32) if tape is None else tape
    if inverse is None:
        inverse = resolved if tape is None else torch.float32
    if inverse not in {torch.float32, resolved}:
        raise ValueError("GDN inverse dtype must be float32 or the tape dtype")
    return precision, resolved, inverse


def _chunk_replay(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    replay: GDNReplay,
    save: bool,
) -> torch.Tensor:
    from .gdn_kernel import PRECISIONS

    dtype = torch.promote_types(torch.promote_types(query.dtype, key.dtype), value.dtype)
    precision, tape, inverse = _core_dtypes(
        replay.precision, replay.tape_dtype, replay.inverse_dtype, dtype
    )
    inputs = (x.float() for x in (query, key, value, alpha, beta))
    return _Chunk.apply(*inputs, replay.chunk_plan, save, tape, inverse, PRECISIONS[precision])


class _HeadPasses(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        replay: GDNReplay,
        save: bool,
    ) -> torch.Tensor:
        inputs = (query, key, value, alpha, beta)
        output = torch.empty_like(value, dtype=torch.float32)
        for start in range(0, key.shape[1], replay.heads_per_pass):
            heads = slice(start, start + replay.heads_per_pass)
            output[:, heads] = _chunk_replay(*(x[:, heads] for x in inputs), replay, False)
        if save:
            ctx.save_for_backward(*inputs)
            ctx.replay = replay
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError("GDN replay supports first-order gradients only")
        replay: GDNReplay = ctx.replay
        inputs = ctx.saved_tensors
        grads = tuple(torch.empty_like(x) for x in inputs)
        for start in range(0, grad_output.shape[1], replay.heads_per_pass):
            heads = slice(start, start + replay.heads_per_pass)
            leaves = tuple(x[:, heads].detach().requires_grad_() for x in inputs)
            with torch.enable_grad(), torch.autocast(grad_output.device.type, enabled=False):
                output = _chunk_replay(*leaves, replay, True)
            parts = torch.autograd.grad(output, leaves, grad_output[:, heads])
            del output
            for grad, part in zip(grads, parts, strict=True):
                grad[:, heads] = part
            del parts
        query, key, value, alpha, beta = grads
        return query, key, value, alpha, beta, None, None


def delta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    replay: GDNReplay,
) -> torch.Tensor:
    """First-order GDN replay of every token's block-view history.

    Torch composes DAG summaries: T dense summaries use O(T H d^2), vectors O(N D H d) at
    execution depth D, factorized reads add O(P H d) for P cached factor columns.
    Triton scans each block version in 64-token chunks and reads view prefixes per level.
    With heads_per_pass it runs that many heads at a time and recomputes them in backward.
    On Triton an auto precision follows the q/k/v dtype and an unset tape follows the precision.
    """
    if replay.read_backend not in {"torch", "triton"}:
        raise ValueError("Read backend must be torch or triton")
    if replay.read_backend == "triton" and not query.is_cuda:
        raise ValueError("Triton GDN reads require CUDA FP32 inputs")
    tapes = {None, torch.float32, torch.float16, torch.bfloat16}
    if replay.tape_dtype not in tapes or replay.inverse_dtype not in tapes:
        raise ValueError("GDN tape and inverse dtypes must be None, float32, float16 or bfloat16")
    narrow = {replay.tape_dtype, replay.inverse_dtype} - {None, torch.float32}
    if narrow and replay.read_backend != "triton":
        raise ValueError("A float16 or bfloat16 GDN tape requires the triton read backend")
    if replay.heads_per_pass < 0:
        raise ValueError("GDN heads per pass must be nonnegative")
    if replay.heads_per_pass and replay.read_backend != "triton":
        raise ValueError("GDN heads per pass requires the triton read backend")
    if replay.precision not in {"auto", "default"}:
        if replay.read_backend != "triton":
            raise ValueError(
                "GDN precision other than auto or default requires the triton read backend"
            )
        from .gdn_kernel import PRECISIONS

        if replay.precision not in PRECISIONS:
            raise ValueError(f"GDN precision must be auto or among {sorted(PRECISIONS)}")
    with torch.autocast(query.device.type, enabled=False):
        inputs = (query, key, value, alpha, beta)
        save = torch.is_grad_enabled() and any(x.requires_grad for x in inputs)
        if replay.read_backend == "triton":
            if replay.heads_per_pass:
                return _HeadPasses.apply(*inputs, replay, save)
            return _chunk_replay(*inputs, replay, save)
        query, key, value, alpha, beta = (x.float() for x in inputs)
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        return _Delta.apply(query, key, value, alpha, beta, replay, save)


def chunk_delta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    replay: GDNReplay,
) -> torch.Tensor:
    """Chunked block-view replay with Triton kernels, taking log decay."""
    if replay.read_backend != "triton" or not query.is_cuda:
        raise ValueError("Chunked GDN reads require a Triton replay and CUDA FP32 inputs")
    return delta(query, key, value, log_alpha.float().exp(), beta, replay)


def _convolve(
    raw: torch.Tensor, sources: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    padded = torch.cat((torch.zeros_like(raw[:1]), raw))
    window = padded[sources + 1]
    mixed = (window.float() * weight.float()).sum(1)
    if bias is not None:
        mixed = mixed + bias.float()
    return F.silu(mixed).to(raw.dtype)


def _convolve_passes(
    raw: torch.Tensor,
    sources: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    passes: int,
) -> torch.Tensor:
    biases = [None] * passes if bias is None else bias.tensor_split(passes)
    parts = zip(raw.tensor_split(passes, 1), weight.tensor_split(passes, 1), biases, strict=True)
    options = {"use_reentrant": False, "preserve_rng_state": False}
    return torch.cat([checkpoint(_convolve, x, sources, w, b, **options) for x, w, b in parts], 1)


def gdn_forward(
    module: torch.nn.Module, hidden_states: torch.Tensor, replay: GDNReplay
) -> torch.Tensor:
    if hidden_states.shape[0] != 1 or module.activation not in {"silu", "swish"}:
        raise ValueError("GDN replay requires one packed sequence and SiLU activation")
    x = hidden_states[0]
    raw = module.in_proj_qkv(x)
    convolution = raw, replay.conv_sources, module.conv1d.weight[:, 0].T, module.conv1d.bias
    if replay.heads_per_pass:
        passes = -(-module.num_v_heads // replay.heads_per_pass)
        mixed = _convolve_passes(*convolution, passes)
    else:
        mixed = _convolve(*convolution)
    q, k, v = mixed.split((module.key_dim, module.key_dim, module.value_dim), dim=-1)
    q = q.view(len(x), module.num_k_heads, module.head_k_dim)
    k = k.view_as(q)
    v = v.view(len(x), module.num_v_heads, module.head_v_dim)
    groups = module.num_v_heads // module.num_k_heads
    q, k = (t.repeat_interleave(groups, dim=1) for t in (q, k))
    beta = module.in_proj_b(x).sigmoid()
    g = -module.A_log.float().exp() * F.softplus(
        module.in_proj_a(x).float() + module.dt_bias.float()
    )
    core = delta(q, k, v, g.exp(), beta, replay).to(raw.dtype)
    z = module.in_proj_z(x).view_as(core)
    core = module.norm(core, z).reshape(len(x), module.value_dim)
    return module.out_proj(core)[None]


def replay_gdn(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    cache_params: Cache | None = None,
    attention_mask: torch.Tensor | None = None,
    *,
    gdn_replay: GDNReplay | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if gdn_replay is None:
        return module._replay_native_forward(
            hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs
        )
    return gdn_forward(module, hidden_states, gdn_replay)
