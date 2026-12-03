# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FP32 Indexer fusion with the original PyTorch head reduction and selection.

Ratio-1 candidate CUDA dots use IEEE FP32 operands loaded directly from BF16 sources.
Only forward-local dots may be overwritten; graph-connected supervision always
uses the original dense operations. No activation is cached.
"""

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _relu_weight_inplace(scores, weights, size, keys: tl.constexpr, BLOCK: tl.constexpr):
        index = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        value = tl.load(scores + index, index < size, other=0)
        weight = tl.load(weights + index // keys, index < size, other=0)
        rectified = tl.where(value < 0.0, 0.0, value)
        tl.store(scores + index, rectified * weight, index < size)

    @triton.jit(do_not_specialize=["size", "keys"])
    def _candidate_relu_weight_inplace(scores, weights, size, keys, BLOCK: tl.constexpr):
        weight_row = tl.program_id(1).to(tl.int64)
        slot = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        index = weight_row * keys + slot
        valid = (slot < keys) & (index < size)
        value = tl.load(scores + index, valid, other=0)
        weight = tl.load(weights + weight_row, weight_row * keys < size, other=0)
        rectified = tl.where(value < 0.0, 0.0, value)
        tl.store(scores + index, rectified * weight, valid)

    @triton.jit
    def _candidate_addresses(
        ids,
        query_sequences,
        query_positions,
        query_valid,
        prefixes,
        key_sequences,
        key_positions,
        key_valid,
        row,
        slot,
        IS_THD: tl.constexpr,
        QUERY_COUNT,
        C,
        BLOCK_SIZE: tl.constexpr,
        LOCAL_WIDTH,
        KEY_COUNT,
        NUM_SEQUENCES,
        ID_STRIDES,
        META_STRIDES,
    ):
        block = tl.load(
            ids + row * ID_STRIDES[0] + (slot // BLOCK_SIZE) * ID_STRIDES[1], slot < C, other=-1
        ).to(tl.int64)
        local = block * BLOCK_SIZE + slot % BLOCK_SIZE
        valid = (slot < C) & (block >= 0) & (local < LOCAL_WIDTH)
        if IS_THD:
            sequence = tl.load(query_sequences + row * META_STRIDES[0]).to(tl.int64)
            position = tl.load(query_positions + row * META_STRIDES[1]).to(tl.int64)
            token_valid = tl.load(query_valid + row * META_STRIDES[2])
            safe_sequence = tl.minimum(tl.maximum(sequence, 0), tl.maximum(NUM_SEQUENCES - 1, 0))
            physical = tl.load(prefixes + safe_sequence * META_STRIDES[3]).to(tl.int64) + local
            in_range = (physical >= 0) & (physical < KEY_COUNT)
            group_valid = tl.load(key_valid + physical * META_STRIDES[6], in_range, other=0)
            group_sequence = tl.load(key_sequences + physical * META_STRIDES[4], in_range, other=-1)
            group_position = tl.load(
                key_positions + physical * META_STRIDES[5], in_range, other=0
            ).to(tl.int64)
            valid = (
                valid
                & in_range
                & token_valid
                & group_valid
                & (sequence == group_sequence)
                & (group_position <= position)
            )
        else:
            physical = local
            query = row % QUERY_COUNT
            valid = valid & (physical >= 0) & (physical < KEY_COUNT) & (physical < query + 1)
        return physical, valid

    # Packed lengths, strides and tile offsets are data, not kernel variants.
    # Also disable scalar specialization and metadata-view pointer alignment
    # specialization; contiguous Q/K/dot allocation alignment stays available.
    @triton.jit(
        do_not_specialize=[
            "ROW_START",
            "QUERY_COUNT",
            "C",
            "LOCAL_WIDTH",
            "KEY_COUNT",
            "NUM_SEQUENCES",
            "Q_STRIDE_S",
            "Q_STRIDE_B",
            "Q_STRIDE_H",
            "Q_STRIDE_D",
            "K_STRIDE_S",
            "K_STRIDE_B",
            "K_STRIDE_D",
            "ID_STRIDE_ROW",
            "ID_STRIDE_COL",
            "META_STRIDE_QSEQ",
            "META_STRIDE_QPOS",
            "META_STRIDE_QVALID",
            "META_STRIDE_PREFIX",
            "META_STRIDE_KSEQ",
            "META_STRIDE_KPOS",
            "META_STRIDE_KVALID",
        ],
        do_not_specialize_on_alignment=[
            "query_sequences",
            "query_positions",
            "query_valid",
            "prefixes",
            "key_sequences",
            "key_positions",
            "key_valid",
        ],
    )
    def _candidate_dot(
        q,
        k,
        ids,
        dots,
        query_sequences,
        query_positions,
        query_valid,
        prefixes,
        key_sequences,
        key_positions,
        key_valid,
        ROW_START,
        IS_THD: tl.constexpr,
        QUERY_COUNT,
        H: tl.constexpr,
        D: tl.constexpr,
        C,
        BLOCK_SIZE: tl.constexpr,
        LOCAL_WIDTH,
        KEY_COUNT,
        NUM_SEQUENCES,
        Q_STRIDE_S,
        Q_STRIDE_B,
        Q_STRIDE_H,
        Q_STRIDE_D,
        K_STRIDE_S,
        K_STRIDE_B,
        K_STRIDE_D,
        ID_STRIDE_ROW,
        ID_STRIDE_COL,
        META_STRIDE_QSEQ,
        META_STRIDE_QPOS,
        META_STRIDE_QVALID,
        META_STRIDE_PREFIX,
        META_STRIDE_KSEQ,
        META_STRIDE_KPOS,
        META_STRIDE_KVALID,
        HM: tl.constexpr,
        KD: tl.constexpr,
        BN: tl.constexpr,
        CONTIGUOUS_THD_QK: tl.constexpr = False,
    ):
        chunk_row = tl.program_id(0).to(tl.int64)
        row = ROW_START + chunk_row
        slot = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
        physical, valid = _candidate_addresses(
            ids,
            query_sequences,
            query_positions,
            query_valid,
            prefixes,
            key_sequences,
            key_positions,
            key_valid,
            row,
            slot,
            IS_THD,
            QUERY_COUNT,
            C,
            BLOCK_SIZE,
            LOCAL_WIDTH,
            KEY_COUNT,
            NUM_SEQUENCES,
            (ID_STRIDE_ROW, ID_STRIDE_COL),
            (
                META_STRIDE_QSEQ,
                META_STRIDE_QPOS,
                META_STRIDE_QVALID,
                META_STRIDE_PREFIX,
                META_STRIDE_KSEQ,
                META_STRIDE_KPOS,
                META_STRIDE_KVALID,
            ),
        )
        if IS_THD:
            query = row
            batch = 0
        else:
            query = row % QUERY_COUNT
            batch = row // QUERY_COUNT
        h = tl.arange(0, HM).to(tl.int64)
        d = tl.arange(0, KD).to(tl.int64)
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            if CONTIGUOUS_THD_QK:
                # Host-verified contiguous THD only. Fixed H/D express the inner
                # layout without specializing packed lengths or pointer offsets.
                tl.static_assert(IS_THD)
                q_address = q + query * H * D + h[:, None] * D + d[None, :]
                k_address = k + physical[None, :] * D + d[:, None]
            else:
                q_address = (
                    q
                    + query * Q_STRIDE_S
                    + batch * Q_STRIDE_B
                    + h[:, None] * Q_STRIDE_H
                    + d[None, :] * Q_STRIDE_D
                )
                k_address = (
                    k
                    + physical[None, :] * K_STRIDE_S
                    + batch * K_STRIDE_B
                    + d[:, None] * K_STRIDE_D
                )
            a = tl.load(q_address, (h[:, None] < H) & (d[None, :] < D), other=0).to(tl.float32)
            b = tl.load(k_address, valid[None, :] & (d[:, None] < D), other=0).to(tl.float32)
            value = tl.dot(a, b, input_precision="ieee")
        else:
            # Scatter masks every slot, but the shared pointwise/reduction path
            # still reads dots. Initialize the entire tile, including tail slots.
            value = tl.full((HM, BN), 0.0, tl.float32)
        tl.store(
            dots + chunk_row * H * C + h[:, None] * C + slot[None, :],
            value,
            (h[:, None] < H) & (slot[None, :] < C),
        )

    @triton.jit(
        do_not_specialize=[
            "ROW_START",
            "QUERY_COUNT",
            "C",
            "LOCAL_WIDTH",
            "KEY_COUNT",
            "NUM_SEQUENCES",
            "ID_STRIDE_ROW",
            "ID_STRIDE_COL",
            "META_STRIDE_QSEQ",
            "META_STRIDE_QPOS",
            "META_STRIDE_QVALID",
            "META_STRIDE_PREFIX",
            "META_STRIDE_KSEQ",
            "META_STRIDE_KPOS",
            "META_STRIDE_KVALID",
        ],
        do_not_specialize_on_alignment=[
            "query_sequences",
            "query_positions",
            "query_valid",
            "prefixes",
            "key_sequences",
            "key_positions",
            "key_valid",
        ],
    )
    def _candidate_scatter(
        values,
        scores,
        ids,
        query_sequences,
        query_positions,
        query_valid,
        prefixes,
        key_sequences,
        key_positions,
        key_valid,
        ROW_START,
        IS_THD: tl.constexpr,
        QUERY_COUNT,
        C,
        BLOCK_SIZE: tl.constexpr,
        LOCAL_WIDTH,
        KEY_COUNT,
        NUM_SEQUENCES,
        ID_STRIDE_ROW,
        ID_STRIDE_COL,
        META_STRIDE_QSEQ,
        META_STRIDE_QPOS,
        META_STRIDE_QVALID,
        META_STRIDE_PREFIX,
        META_STRIDE_KSEQ,
        META_STRIDE_KPOS,
        META_STRIDE_KVALID,
        BLOCK: tl.constexpr,
    ):
        chunk_row = tl.program_id(0).to(tl.int64)
        row = ROW_START + chunk_row
        slot = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        physical, valid = _candidate_addresses(
            ids,
            query_sequences,
            query_positions,
            query_valid,
            prefixes,
            key_sequences,
            key_positions,
            key_valid,
            row,
            slot,
            IS_THD,
            QUERY_COUNT,
            C,
            BLOCK_SIZE,
            LOCAL_WIDTH,
            KEY_COUNT,
            NUM_SEQUENCES,
            (ID_STRIDE_ROW, ID_STRIDE_COL),
            (
                META_STRIDE_QSEQ,
                META_STRIDE_QPOS,
                META_STRIDE_QVALID,
                META_STRIDE_PREFIX,
                META_STRIDE_KSEQ,
                META_STRIDE_KPOS,
                META_STRIDE_KVALID,
            ),
        )
        value = tl.load(values + chunk_row * C + slot, slot < C, other=0)
        # Invalid slots never issue a store, so cannot alias a valid physical key.
        tl.store(scores + row * KEY_COUNT + physical, value, valid)

    @triton.jit(do_not_specialize=["columns", "elements", "shift"])
    def _stable_topk_keys(scores, keys, columns, elements, shift, BLOCK: tl.constexpr):
        offset = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        bits = tl.load(scores + offset, offset < elements, other=0).to(tl.uint32, bitcast=True)
        # Canonicalize only signed zero; integer comparisons preserve subnormals.
        bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits).to(tl.uint32)
        ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        key = (ordered.to(tl.int64) << shift) + (columns - 1 - offset % columns)
        tl.store(keys + offset, key, offset < elements)


def _opt_in(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def full_causal_prefix_enabled() -> bool:
    """Enable causal column pruning on native packed Full selection only."""
    return _opt_in("MCORE_CSA2_FULL_CAUSAL_PREFIX")


def stable_topk_enabled() -> bool:
    """Enable exact stable token selection with native fallback."""
    return _opt_in("MCORE_CSA2_STABLE_TOPK")


def sparse_kv_accum_enabled() -> bool:
    """Enable direct FP32 KV gradient accumulation for eligible CSA2 attention."""
    return _opt_in("MCORE_CSA2_SPARSE_KV_ACCUM")


def maybe_stable_topk(scores: torch.Tensor, width: int) -> torch.Tensor | None:
    """Return the unsorted stable selection, or let the caller run native sort."""
    columns = scores.shape[-1]
    if (
        triton is None
        or not scores.is_cuda
        or scores.dtype != torch.float32
        or not scores.is_contiguous()
        or not scores.numel()
        or columns < 8192
        or not 0 < width < columns
        or (columns - 1).bit_length() > 30
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    # Native CUDA sorts can distinguish NaN payloads. Preserve their behavior
    # rather than assigning a synthetic rank, including for mixed-sign NaNs.
    if scores.isnan().any().item():
        return None
    keys = torch.empty_like(scores, dtype=torch.int64)
    _stable_topk_keys[(triton.cdiv(scores.numel(), 1024),)](
        scores, keys, columns, scores.numel(), (columns - 1).bit_length(), 1024
    )
    return keys.topk(width, dim=-1, sorted=False).indices


def indexer_fusion_enabled() -> bool:
    value = os.environ.get("MCORE_CSA2_INDEXER_FUSION", "0")
    if value not in ("0", "1"):
        raise ValueError("MCORE_CSA2_INDEXER_FUSION must be 0 or 1")
    return value == "1"


def candidate_scoring_enabled() -> bool:
    """Opt-in candidate-only FP32 scoring, independent of pointwise fusion."""
    value = os.environ.get("MCORE_CSA2_CANDIDATE_SCORING", "0")
    if value not in ("0", "1"):
        raise ValueError("MCORE_CSA2_CANDIDATE_SCORING must be 0 or 1")
    return value == "1"


def indexer_sort_rows(default: int) -> int:
    """Optional Indexer-only sort batching; never changes Attention query chunks."""
    value = os.environ.get("MCORE_CSA2_INDEXER_SORT_ROWS")
    if value is None:
        return default
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("MCORE_CSA2_INDEXER_SORT_ROWS must be a positive integer")
    return int(value)


def relu_weight_sum(scores: torch.Tensor, weights: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Consume a fresh FP32 GEMM result, preserving the native sum's reduction order."""
    eligible = (
        indexer_fusion_enabled()
        and triton is not None
        and not torch.is_grad_enabled()
        and not scores.requires_grad
        and scores.is_cuda
        and scores.dtype == torch.float32
        and weights.dtype == torch.float32
        and scores.device == weights.device
        and scores.is_contiguous()
        and tuple(weights.shape) == tuple(scores.shape[:-1])
        and scores.numel() >= 64 * 1024 * 1024
    )
    if not eligible:
        if (
            indexer_fusion_enabled()
            and not torch.is_grad_enabled()
            and not scores.requires_grad
            and scores.dtype == weights.dtype == torch.float32
        ):
            return scores.relu_().mul_(weights.unsqueeze(-1)).sum(dim=head_dim)
        return (scores.relu() * weights.unsqueeze(-1)).sum(dim=head_dim)
    weight_values = weights.contiguous()
    _relu_weight_inplace[(triton.cdiv(scores.numel(), 1024),)](
        scores,
        weight_values,
        scores.numel(),
        scores.shape[-1],
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return scores.sum(dim=head_dim)


# Fixed byte budget, independent of PP/CP/token topology. CUDA has no key gather;
# CPU retains the conservative gathered-key bound as a numerical oracle.
_CANDIDATE_SCORING_MAX_BYTES = 128 * 1024 * 1024
_CANDIDATE_SCORING_ROWS = 128


def _candidate_contiguous_thd_qk(q: torch.Tensor, k: torch.Tensor, is_thd: bool) -> bool:
    return is_thd and q.is_contiguous() and k.is_contiguous()


def _candidate_check(condition: torch.Tensor, message: str) -> None:
    if condition.is_cuda:
        torch._assert_async(condition, message)
    elif not bool(condition):
        raise ValueError(message)


def candidate_projected_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    block_size: int,
    ratio: int,
    query_chunk_size: int,
    *,
    thd_layout=None,
    compressed_layout=None,
) -> torch.Tensor | None:
    """Score only compact candidates into original physical score columns.

    Only eligible uncompressed candidate consumers use this path.
    Only no-grad BF16 Q/K/W sources are eligible; arbitrary FP32 storage falls
    back, including FP32 K without an explicit BF16 source. CUDA directly loads
    candidate keys into IEEE FP32 dot tiles, then uses the original torch head
    reduction. CPU keeps the BF16-source FP32 bmm oracle. This is NOT a universal
    bitwise SGEMM equivalence claim; each GPU acceptance case must remain strict.
    The caller must keep the original dense path for supervision. Sorted unique
    int32 IDs, trailing -1 slots and exact lengths are required (fail closed).
    Unlike to_mask, lengths are validated, never used to silently omit IDs.
    Unsupported local CP compression uses the original path; canonical GLOBAL
    CP keys use their actual padded prefixes and validated physical metadata.
    A wide candidate set or a single row exceeding the byte budget also falls
    back, without materializing [all queries, candidates, D].
    """
    if torch.is_grad_enabled() or any(t.dtype != torch.bfloat16 for t in (q, k, weights)):
        # Arbitrary FP32 inputs have demonstrated non-bitwise SGEMM/bmm
        # differences. Do not infer BF16 provenance from FP32 key storage.
        return None
    if type(ratio) is int and ratio == 2:
        return None
    is_thd = thd_layout is not None
    if q.ndim != (3 if is_thd else 4) or k.ndim != (2 if is_thd else 3):
        raise ValueError("CSA2 candidate scoring requires projected THD or SBHD inputs")
    output_shape = (q.shape[0],) if is_thd else (q.shape[1], q.shape[0])
    if (
        type(block_size) is not int
        or block_size <= 0
        or type(ratio) is not int
        or ratio != 1
        or indices.dtype != torch.int32
        or lengths.dtype != torch.int32
        or tuple(indices.shape[:-1]) != output_shape
        or tuple(lengths.shape) != output_shape
        or indices.device != q.device
        or lengths.device != q.device
        or k.device != q.device
        or weights.device != q.device
        or k.shape[-1] != q.shape[-1]
        or tuple(weights.shape) != tuple(q.shape[:-1])
        or (not is_thd and k.shape[1] != q.shape[1])
    ):
        raise ValueError("CSA2 candidate scoring received incompatible candidate metadata")
    key_count = k.shape[0]
    local_width = key_count
    if is_thd:
        if compressed_layout is None or compressed_layout.ratio != 1:
            raise ValueError("CSA2 candidate scoring requires matching THD compression metadata")
        if (
            thd_layout.total_tokens != q.shape[0]
            or compressed_layout.capacity != key_count
            or thd_layout.sequence_ids.shape != (q.shape[0],)
            or thd_layout.position_ids.shape != (q.shape[0],)
            or thd_layout.valid_tokens.shape != (q.shape[0],)
            or compressed_layout.sequence_ids.shape != (key_count,)
            or compressed_layout.position_ids.shape != (key_count,)
            or compressed_layout.valid_groups.shape != (key_count,)
            or thd_layout.valid_tokens.dtype != torch.bool
            or compressed_layout.valid_groups.dtype != torch.bool
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (
                    thd_layout.sequence_ids,
                    thd_layout.position_ids,
                    compressed_layout.sequence_ids,
                    compressed_layout.position_ids,
                    compressed_layout.cu_seqlens_padded,
                )
            )
            or type(compressed_layout.max_seqlen) is not int
            or compressed_layout.cp_size < 1
            or compressed_layout.cu_seqlens_padded.numel() != thd_layout.cu_seqlens_padded.numel()
            or any(
                t.device != q.device
                for t in (
                    thd_layout.sequence_ids,
                    thd_layout.position_ids,
                    thd_layout.valid_tokens,
                    compressed_layout.sequence_ids,
                    compressed_layout.position_ids,
                    compressed_layout.valid_groups,
                    compressed_layout.cu_seqlens_padded,
                )
            )
        ):
            raise ValueError("CSA2 candidate scoring received incompatible THD metadata")
        # Local compact CP keys retain GLOBAL positions but LOCAL prefixes.
        # Do not infer their addressing from ratio or CP rank.
        if compressed_layout.cp_size != 1:
            return None
        local_width = compressed_layout.max_seqlen
        prefixes = compressed_layout.cu_seqlens_padded
        num_sequences = prefixes.numel() - 1
        if prefixes.ndim != 1 or num_sequences < 0 or local_width < 0:
            raise ValueError("CSA2 candidate scoring received invalid THD physical prefixes")
        _candidate_check(
            (prefixes[0] == 0) & (prefixes.diff() >= 0).all() & (prefixes[-1] <= key_count),
            "CSA2 candidate scoring requires canonical THD physical prefixes",
        )
        query_ids = thd_layout.sequence_ids
        group_ids = compressed_layout.sequence_ids
        _candidate_check(
            (
                (~thd_layout.valid_tokens)
                | ((query_ids >= 0) & (query_ids < num_sequences) & (thd_layout.position_ids >= 0))
            ).all(),
            "CSA2 candidate scoring received invalid THD query metadata",
        )
        _candidate_check(
            (
                (~compressed_layout.valid_groups)
                | (
                    (group_ids >= 0)
                    & (group_ids < num_sequences)
                    & (compressed_layout.position_ids >= 0)
                    & (compressed_layout.position_ids < local_width)
                )
            ).all(),
            "CSA2 candidate scoring received invalid THD group metadata",
        )
        safe_group_ids = group_ids.clamp(0, max(num_sequences - 1, 0)).long()
        physical = prefixes[safe_group_ids].long() + compressed_layout.position_ids
        _candidate_check(
            (
                (~compressed_layout.valid_groups)
                | (
                    (physical == torch.arange(key_count, device=q.device))
                    & (physical < prefixes[(safe_group_ids + 1).clamp_max(num_sequences)])
                )
            ).all(),
            "CSA2 candidate scoring cannot infer noncanonical THD key addressing",
        )
    num_blocks = (local_width + block_size - 1) // block_size
    valid_ids = indices >= 0
    _candidate_check(
        ((indices == -1) | (valid_ids & (indices < num_blocks))).all()
        & (lengths == valid_ids.sum(-1)).all(),
        "CSA2 candidate scoring requires in-range IDs and exact candidate lengths",
    )
    ordered = indices.masked_fill(~valid_ids, torch.iinfo(torch.int32).max)
    _candidate_check(
        (
            (ordered[..., 1:] > ordered[..., :-1])
            | ((indices[..., 1:] == -1) & (indices[..., :-1] == -1))
        ).all(),
        "CSA2 candidate scoring requires sorted unique IDs with trailing -1 slots",
    )
    candidate_width = indices.shape[-1] * block_size
    heads, dim = q.shape[-2:]
    if q.is_cuda:
        if triton is None or heads < 1 or dim < 1:
            return None
        # IEEE dot tile resource guard, not a topology/length specialization.
        padded_heads = max(16, triton.next_power_of_2(heads))
        padded_dim = max(16, triton.next_power_of_2(dim))
        if padded_heads * padded_dim > 32768:
            return None
        # Compact FP32 dots + reduced values, FP32 weight conversion/scaling,
        # and physical output rows. No [Q,C,D] or extra full-score copy exists.
        bytes_per_row = candidate_width * (4 * heads + 4) + 12 * heads + 64 + 4 * key_count
    else:
        # Keep the conservative CPU oracle bound for gathered keys, dots/product,
        # reduction and int64 address/validity temporaries. Q is chunked.
        bytes_per_row = (
            candidate_width * (8 * dim + 16 * heads + 64) + 4 * heads * dim + 4 * (key_count + 1)
        )
    if candidate_width >= key_count and key_count > 0:
        return None
    if bytes_per_row > _CANDIDATE_SCORING_MAX_BYTES:
        return None
    scores = q.new_full((*output_shape, key_count), -torch.inf, dtype=torch.float32)
    if not scores.numel() or candidate_width == 0:
        return scores
    row_limit = min(
        _CANDIDATE_SCORING_ROWS, max(1, _CANDIDATE_SCORING_MAX_BYTES // max(bytes_per_row, 1))
    )
    if query_chunk_size > 0:
        row_limit = min(row_limit, query_chunk_size)
    flat_ids = indices.reshape(-1, indices.shape[-1])
    flat_scores = scores.reshape(-1, key_count)
    scale = dim**-0.5 * heads**-0.5
    if q.is_cuda:
        if is_thd:
            metadata = (
                thd_layout.sequence_ids,
                thd_layout.position_ids,
                thd_layout.valid_tokens,
                prefixes,
                compressed_layout.sequence_ids,
                compressed_layout.position_ids,
                compressed_layout.valid_groups,
            )
            q_strides = (q.stride(0), 0, q.stride(1), q.stride(2))
            k_strides = (k.stride(0), 0, k.stride(1))
            weight_rows = weights
        else:
            # Dead THD pointer arguments are never dereferenced in SBHD kernels.
            metadata = (indices,) * 7
            num_sequences = 0
            q_strides = q.stride()
            k_strides = k.stride()
            weight_rows = weights.transpose(0, 1)
        common = dict(
            IS_THD=is_thd,
            QUERY_COUNT=q.shape[0],
            C=candidate_width,
            BLOCK_SIZE=block_size,
            LOCAL_WIDTH=local_width,
            KEY_COUNT=key_count,
            NUM_SEQUENCES=num_sequences,
            ID_STRIDE_ROW=flat_ids.stride(0),
            ID_STRIDE_COL=flat_ids.stride(1),
            META_STRIDE_QSEQ=metadata[0].stride(0),
            META_STRIDE_QPOS=metadata[1].stride(0),
            META_STRIDE_QVALID=metadata[2].stride(0),
            META_STRIDE_PREFIX=metadata[3].stride(0),
            META_STRIDE_KSEQ=metadata[4].stride(0),
            META_STRIDE_KPOS=metadata[5].stride(0),
            META_STRIDE_KVALID=metadata[6].stride(0),
            num_warps=4,
            enable_fp_fusion=False,
        )
        for start in range(0, flat_ids.shape[0], row_limit):
            end = min(start + row_limit, flat_ids.shape[0])
            dots = torch.empty(
                (end - start, heads, candidate_width), device=q.device, dtype=torch.float32
            )
            _candidate_dot[(end - start, triton.cdiv(candidate_width, 32))](
                q,
                k,
                flat_ids,
                dots,
                *metadata,
                start,
                H=heads,
                D=dim,
                Q_STRIDE_S=q_strides[0],
                Q_STRIDE_B=q_strides[1],
                Q_STRIDE_H=q_strides[2],
                Q_STRIDE_D=q_strides[3],
                K_STRIDE_S=k_strides[0],
                K_STRIDE_B=k_strides[1],
                K_STRIDE_D=k_strides[2],
                HM=padded_heads,
                KD=padded_dim,
                BN=32,
                CONTIGUOUS_THD_QK=_candidate_contiguous_thd_qk(q, k, is_thd),
                **common,
            )
            if is_thd:
                scaled_weights = (weight_rows[start:end].float() * scale).contiguous()
            else:
                # Flatten only this bounded weight tile, never the projected keys.
                rows = torch.arange(start, end, device=q.device)
                scaled_weights = weight_rows[rows // q.shape[0], rows % q.shape[0]].float() * scale
            _candidate_relu_weight_inplace[
                (triton.cdiv(candidate_width, 1024), (end - start) * heads)
            ](
                dots,
                scaled_weights,
                dots.numel(),
                candidate_width,
                BLOCK=1024,
                num_warps=4,
                enable_fp_fusion=False,
            )
            # Keep native FP32 head summation order, even for padded dot tiles.
            values = dots.sum(dim=1)
            _candidate_scatter[(end - start, triton.cdiv(candidate_width, 256))](
                values, flat_scores, flat_ids, *metadata, start, BLOCK=256, **common
            )
            del dots, scaled_weights, values
        return scores
    offsets = torch.arange(block_size, device=q.device)
    for start in range(0, flat_ids.shape[0], row_limit):
        end = min(start + row_limit, flat_ids.shape[0])
        block_ids = flat_ids[start:end].long()
        local = (block_ids.unsqueeze(-1) * block_size + offsets).flatten(1)
        valid = (block_ids >= 0).repeat_interleave(block_size, -1) & (local < local_width)
        if is_thd:
            sequence_ids = (
                thd_layout.sequence_ids[start:end].clamp(0, max(num_sequences - 1, 0)).long()
            )
            physical = prefixes[sequence_ids].long().unsqueeze(-1) + local
            safe = physical.clamp(0, key_count - 1).long()
            valid = (
                valid
                & (physical >= 0)
                & (physical < key_count)
                & thd_layout.valid_tokens[start:end, None]
                & compressed_layout.valid_groups[safe]
                & (thd_layout.sequence_ids[start:end, None] == compressed_layout.sequence_ids[safe])
                & (compressed_layout.position_ids[safe] <= thd_layout.position_ids[start:end, None])
            )
            selected_keys = k[safe].float()
            query = q[start:end].float()
            scaled_weights = weights[start:end].float() * scale
        else:
            rows = torch.arange(start, end, device=q.device)
            batch_ids, query_ids = rows // q.shape[0], rows % q.shape[0]
            physical = local
            safe = physical.clamp(0, key_count - 1).long()
            valid = valid & (physical >= 0) & (physical < query_ids[:, None] + 1)
            selected_keys = k[safe, batch_ids[:, None]].float()
            query = q[query_ids, batch_ids].float()
            scaled_weights = weights[query_ids, batch_ids].float() * scale
        dots = torch.bmm(query, selected_keys.transpose(1, 2)).relu_()
        values = (dots * scaled_weights.unsqueeze(-1)).sum(1)
        # Invalid addresses may alias real keys. Redirect ALL invalid slots to
        # a private sentinel column before scatter, never clobber a valid score.
        destination = torch.cat(
            (flat_scores[start:end], values.new_full((end - start, 1), -torch.inf)), 1
        )
        destination.scatter_(
            1,
            physical.masked_fill(~valid, key_count).long(),
            values.masked_fill(~valid, -torch.inf),
        )
        flat_scores[start:end].copy_(destination[:, :key_count])
        # Do not retain the previous tile while allocating the next gather/GEMM.
        del selected_keys, query, scaled_weights, dots, values, destination
        del block_ids, local, valid, physical, safe
    return scores
