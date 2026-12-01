# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Standalone r1 (ratio 1) candidate-scoring dynamic-packing JIT/GPU acceptance; never launches training.

Use --compile-only for real CUDA compilation without a GPU. Optional cached
sample lengths reproduce packing geometry, not training order or model tensors.
"""

import argparse
import hashlib
import inspect
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from megatron.core.fusions import fused_csa2_indexer as scoring
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2Indexer
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
    build_csa2_thd_layout,
)


def _packs(dataset: Path | None, count: int) -> tuple[list[list[int]], dict]:
    if dataset is None:
        values = [[515 + i * 17 + j * 13 for j in range((1, 2, 3, 5)[i % 4])] for i in range(count)]
        return values, {"kind": "synthetic_variable_packs"}
    import binpacking
    import pyarrow as pa
    import pyarrow.ipc as ipc

    lengths = []
    sources = []
    for path in sorted(dataset.glob("data-*.arrow")):
        with pa.memory_map(str(path), "r") as source:
            for batch in ipc.open_stream(source):
                column = batch.column(batch.schema.get_field_index("lengths"))
                lengths.extend(sum(value) for value in column.to_pylist() if value)
                if len(lengths) >= 1000:
                    break
        sources.append(str(path))
        if len(lengths) >= 1000:
            break
    if not lengths:
        raise ValueError("cached dataset has no sample lengths")
    bins = binpacking.to_constant_volume(lengths, 131072)
    values = [list(value) for value in bins[:count]]
    if len(values) != count or any(sum(value) > 131072 for value in values):
        raise ValueError("insufficient bounded packs or sample exceeds 128K")
    return values, {
        "kind": "cached_sample_lengths_binpacking",
        "dataset": str(dataset),
        "arrow_sources": sources,
        "sample_lengths_sha256": hashlib.sha256(json.dumps(lengths).encode()).hexdigest(),
        "packing_capacity": 131072,
        "training_order_replayed": False,
        "model_tensors": "seeded synthetic BF16 projections",
    }


def _geometry(lengths, cp_size, ratio, chunk_size, blocks):
    total = math.ceil(sum(lengths) / cp_size) * cp_size
    physical = list(lengths)
    physical[-1] += total - sum(lengths)
    width = max(physical) // ratio
    keys = min(total // ratio, len(lengths) * width)
    capacity = min(blocks, math.ceil(width / 8))
    return dict(
        total=total,
        queries=total // cp_size,
        keys=keys,
        local_width=width,
        sequences=len(lengths),
        candidate_width=capacity * 8,
        chunk=chunk_size,
    )


_FIXED_SCALARS = {"IS_THD", "H", "D", "BLOCK_SIZE", "HM", "KD", "BN", "BLOCK", "CONTIGUOUS_THD_QK"}
_DYNAMIC_METADATA_POINTERS = {
    "query_sequences",
    "query_positions",
    "query_valid",
    "prefixes",
    "key_sequences",
    "key_positions",
    "key_valid",
}


def _check_dynamic_specialization(kernel, arguments, specialization):
    for parameter, entry in zip(kernel.params, specialization, strict=True):
        if parameter.name in _FIXED_SCALARS:
            assert (
                parameter.is_constexpr
            ), f"fixed kernel structure lost constexpr: {parameter.name}"
            assert entry == ("constexpr", arguments[parameter.name])
        if parameter.name in _DYNAMIC_METADATA_POINTERS:
            assert (
                parameter.do_not_specialize_on_alignment
            ), f"metadata pointer alignment specialized: {kernel.__name__}.{parameter.name}"
            assert (
                entry[0].startswith("*") and entry[1] == ""
            ), f"metadata pointer alignment signature: {kernel.__name__}.{parameter.name}: {entry}"
        if isinstance(arguments[parameter.name], int) and parameter.name not in _FIXED_SCALARS:
            assert (
                parameter.do_not_specialize and not parameter.is_constexpr
            ), f"dynamic parameter lost do_not_specialize: {kernel.__name__}.{parameter.name}"
            assert entry == (
                "i32",
                None,
            ), f"dynamic scalar specialized: {kernel.__name__}.{parameter.name}: {entry}"


def _compile_only(packs, args):
    if args.ratio != 1:
        raise ValueError("candidate-scoring acceptance supports ratio 1 only")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.compiler import ASTSource
    from triton.runtime.jit import compute_cache_key, create_function_from_signature

    backend = CUDABackend(GPUTarget("cuda", 90, 32))
    kernels = (
        scoring._candidate_dot,
        scoring._candidate_scatter,
        scoring._candidate_relu_weight_inplace,
    )
    compiled = {kernel.__name__: {} for kernel in kernels}
    binders = {
        kernel.__name__: create_function_from_signature(
            inspect.signature(kernel.fn), kernel.params, backend
        )
        for kernel in kernels
    }
    pointer_types = {
        "q": torch.bfloat16,
        "k": torch.bfloat16,
        "ids": torch.int32,
        "dots": torch.float32,
        "values": torch.float32,
        "scores": torch.float32,
        "weights": torch.float32,
        "query_sequences": torch.int64,
        "query_positions": torch.int64,
        "query_valid": torch.bool,
        "prefixes": torch.int32,
        "key_sequences": torch.int64,
        "key_positions": torch.int64,
        "key_valid": torch.bool,
    }
    pointers = {name: torch.empty(16, dtype=dtype) for name, dtype in pointer_types.items()}
    probe_count = 0

    def check_and_compile(kernel, values):
        nonlocal probe_count
        kwargs = {p.name: values[p.name] for p in kernel.params}
        if kernel is scoring._candidate_scatter:
            kwargs["BLOCK"] = 256
        kwargs.update(num_warps=4, enable_fp_fusion=False)
        bound, specialization, options = binders[kernel.__name__](**kwargs)
        _check_dynamic_specialization(kernel, kwargs, specialization)
        probe_count += 1
        key = compute_cache_key({}, specialization, options)
        scope = (
            "shared"
            if kernel is scoring._candidate_relu_weight_inplace
            else ("thd" if values["IS_THD"] else "sbhd")
        )
        if kernel is scoring._candidate_dot and values["IS_THD"]:
            scope += "_contiguous" if values["CONTIGUOUS_THD_QK"] else "_generic"
        cache = compiled[kernel.__name__].setdefault(scope, {})
        if key not in cache:
            opt, signature, constants, attrs = kernel._pack_args(
                backend, kwargs, bound, specialization, options
            )
            started = time.perf_counter()
            binary = triton.compile(
                ASTSource(kernel, signature, constants, attrs),
                target=backend.target,
                options=opt.__dict__,
            )
            cache[key] = dict(
                layout=scope,
                seconds=time.perf_counter() - started,
                cubin_bytes=len(binary.asm["cubin"]),
            )
        assert len(cache) == 1, f"dynamic JIT key churn: {kernel.__name__}.{scope}"

    rows = []
    for number, lengths in enumerate(packs):
        blocks = max(1, args.blocks - number % 3)
        geometry = _geometry(lengths, args.cp_size, args.ratio, args.query_chunk, blocks)
        if geometry["candidate_width"] >= geometry["keys"]:
            raise ValueError("acceptance pack would take the wide-candidate fallback")
        counts = [
            min(args.query_chunk, geometry["queries"]),
            geometry["queries"] % args.query_chunk or args.query_chunk,
        ]
        for is_thd, contiguous_qk in ((True, True), (True, False), (False, False)):
            for query_count in counts:
                for start in (0, 1, 16, 49, 98):
                    values = {
                        **pointers,
                        "ROW_START": start,
                        "IS_THD": is_thd,
                        "CONTIGUOUS_THD_QK": contiguous_qk,
                        "QUERY_COUNT": query_count,
                        "H": 32,
                        "D": 128,
                        "C": geometry["candidate_width"],
                        "BLOCK_SIZE": 8,
                        "LOCAL_WIDTH": geometry["local_width"],
                        "KEY_COUNT": geometry["keys"],
                        "NUM_SEQUENCES": geometry["sequences"] if is_thd else 0,
                        "HM": 32,
                        "KD": 128,
                        "BN": 32,
                        "BLOCK": 1024,
                        "size": query_count * 32 * geometry["candidate_width"],
                        "keys": geometry["candidate_width"],
                    }
                    for index, name in enumerate(
                        (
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
                        )
                    ):
                        values[name] = (0, 1, 7, 16, 49)[(number + index) % 5]
                    for kernel in kernels:
                        check_and_compile(kernel, values)
                        if number == 0 and start == 0 and query_count == counts[0]:
                            for parameter in kernel.params:
                                if isinstance(values[parameter.name], int) and (
                                    parameter.name not in _FIXED_SCALARS
                                ):
                                    for value in (0, 1, 15, 16, 17):
                                        check_and_compile(
                                            kernel, dict(values, **{parameter.name: value})
                                        )
        rows.append(geometry)
    assert set(compiled["_candidate_dot"]["thd_contiguous"]).isdisjoint(
        compiled["_candidate_dot"]["thd_generic"]
    ), "contiguous/generic kernel structure did not produce distinct fixed variants"
    return {
        "status": "PASS_OFFLINE_SM90_COMPILATION_AND_DYNAMIC_KEYS",
        "gpu_execution": False,
        "geometry": rows,
        "scalar_probe_count": probe_count,
        "scalar_probe_values": [0, 1, 15, 16, 17],
        "probe_scope": "independent binder scalars; no GPU dereference of probe pointers",
        "compiled_variants": {
            name: [item for cache in scopes.values() for item in cache.values()]
            for name, scopes in compiled.items()
        },
    }


def _require_candidate_scores(result):
    assert result is not None, "acceptance candidate scoring fell back to dense"
    return result


def _assert_exact_scores(actual, expected):
    exact = torch.equal(actual, expected)
    if not exact:
        finite = torch.isfinite(actual) & torch.isfinite(expected)
        error = (actual - expected).abs().masked_fill(~finite, 0).max().item()
        raise AssertionError(f"candidate score not bitwise exact; finite max_abs_diff={error}")
    return exact


def _gpu(packs, args):
    if args.ratio != 1:
        raise ValueError("candidate-scoring acceptance supports ratio 1 only")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; use --compile-only for offline compilation")
    from megatron.core.transformer.experimental_attention_variant import csa2 as runtime

    torch.cuda.set_device(args.device)
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        raise RuntimeError("less than 8 GiB free; do not run on an occupied GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.environ["MCORE_CSA2_INDEXER_FUSION"] = "0"
    kernels = (
        scoring._candidate_dot,
        scoring._candidate_scatter,
        scoring._candidate_relu_weight_inplace,
    )
    device = torch.cuda.current_device()
    for kernel in kernels:
        kernel.device_caches.clear()

    def variant_counts():
        return {kernel.__name__: len(kernel.device_caches[device][0]) for kernel in kernels}

    model = CSA2Indexer.__new__(CSA2Indexer)
    nn.Module.__init__(model)
    model.head_dim, model.n_heads, model.compress_ratio, model.topk = 128, 32, args.ratio, 512
    model.config = SimpleNamespace(csa_query_chunk_size=args.query_chunk)
    model.precision = "bf16"
    rows = []
    for number, lengths in enumerate(packs):
        blocks = max(1, args.blocks - number % 3)
        geometry = _geometry(lengths, args.cp_size, args.ratio, args.query_chunk, blocks)
        if geometry["candidate_width"] >= geometry["keys"]:
            raise ValueError("acceptance pack would take the wide-candidate fallback")
        local = geometry["queries"]
        if local <= args.query_chunk:
            raise ValueError("acceptance needs multiple query chunks; reduce --query-chunk")
        logical = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32
        )
        physical = logical.clone()
        physical[-1] = geometry["total"]
        params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=logical,
            cu_seqlens_kv=logical,
            cu_seqlens_q_padded=physical,
            cu_seqlens_kv_padded=physical,
            max_seqlen_q=max(physical.diff().tolist()),
            max_seqlen_kv=max(physical.diff().tolist()),
        )
        full = build_csa2_thd_layout(params, geometry["total"])
        compressed = full.for_compression(args.ratio)
        offset = (number % args.cp_size) * local
        layout = replace(
            full,
            total_tokens=local,
            cp_rank=number % args.cp_size,
            cp_size=args.cp_size,
            sequence_ids=full.sequence_ids[offset : offset + local],
            position_ids=full.position_ids[offset : offset + local],
            valid_tokens=full.valid_tokens[offset : offset + local],
        )
        torch.manual_seed(17 + number)
        q = torch.randn(local, 32, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(compressed.capacity, 128, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(local, 32, device="cuda", dtype=torch.bfloat16)
        width = min(blocks, math.ceil(compressed.max_seqlen / 8))
        ids = torch.arange(width, device="cuda", dtype=torch.int32).expand(local, -1).clone()
        candidates = CSA2CandidateBlocks(
            ids, torch.full((local,), width, device="cuda", dtype=torch.int32), 8
        )
        common = dict(candidates=candidates, thd_layout=layout, compressed_layout=compressed)
        samples = {}
        original = model._score_projected
        chunks = math.ceil(local / args.query_chunk)
        before_counts = variant_counts()
        score_checks = []
        candidate_calls = 0

        def checked_candidate(*values, **kwargs):
            nonlocal candidate_calls
            result = _require_candidate_scores(
                scoring.candidate_projected_scores(*values, **kwargs)
            )
            candidate_calls += 1
            return result

        def recorded(*values, **kwargs):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = original(*values, **kwargs)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - started) * 1000)
            if kwargs.get("candidate_scoring"):
                expected = original(*values, **dict(kwargs, candidate_scoring=False))
                score_checks.append(_assert_exact_scores(result, expected))
                del expected
            return result

        with (
            torch.no_grad(),
            patch.object(runtime, "candidate_projected_scores", checked_candidate),
        ):
            with patch.object(model, "_score_projected", recorded):
                for label, enabled in (("original_dense", False), ("candidate", True)):
                    times = []
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    indices, _ = model._select_projected_chunks(
                        q, k, weights, **common, return_candidates=False, candidate_scoring=enabled
                    )
                    torch.cuda.synchronize()
                    assert len(times) == chunks
                    samples[label] = dict(
                        diagnostic_wall_ms=(time.perf_counter() - started) * 1000,
                        first_ms=times[0],
                        last_ms=times[-1],
                        middle_ms=times[1:-1],
                    )
                    if not enabled:
                        expected_indices = indices
                    else:
                        indices_exact = torch.equal(indices, expected_indices)
                        assert indices_exact, "stable indices differ from original dense"
                        assert (
                            candidate_calls == chunks
                        ), "candidate scoring did not run every chunk"
            for label, enabled, fusion in (
                ("original_dense", False, "0"),
                ("fused_dense", False, "1"),
                ("candidate", True, "0"),
            ):
                os.environ["MCORE_CSA2_INDEXER_FUSION"] = fusion
                if label == "fused_dense":
                    warm_indices, _ = model._select_projected_chunks(
                        q, k, weights, **common, return_candidates=False, candidate_scoring=False
                    )
                    assert torch.equal(warm_indices, expected_indices)
                    del warm_indices
                calls_before = candidate_calls
                torch.cuda.synchronize()
                started = time.perf_counter()
                clean_indices, _ = model._select_projected_chunks(
                    q, k, weights, **common, return_candidates=False, candidate_scoring=enabled
                )
                torch.cuda.synchronize()
                samples.setdefault(label, {})["warm_selection_wall_ms"] = (
                    time.perf_counter() - started
                ) * 1000
                assert torch.equal(
                    clean_indices, expected_indices
                ), f"{label} stable indices differ"
                if enabled:
                    assert candidate_calls - calls_before == chunks
                del clean_indices
        counts = variant_counts()
        delta = {name: value - before_counts[name] for name, value in counts.items()}
        assert all(value == 1 for value in counts.values()), f"dynamic compile churn: {counts}"
        assert len(score_checks) == chunks and all(score_checks)
        rows.append(
            dict(
                pack=number,
                geometry=geometry,
                scores_exact=all(score_checks),
                scores_checked_chunks=len(score_checks),
                indices_exact=indices_exact,
                candidate_calls=candidate_calls,
                timings=samples,
                compiled_variants=counts,
                new_compiled_variants=delta,
            )
        )
        del expected_indices, indices, q, k, weights, ids, candidates
    return {
        "status": "PASS_DYNAMIC_PROJECTED_GPU_NOT_TRAINING",
        "gpu_execution": True,
        "gpu": torch.cuda.get_device_name(),
        "oracle": "original dense, MCORE_CSA2_INDEXER_FUSION=0; strict bitwise scores and indices",
        "geometry_scope": "global-key CP-like query partitions; no collectives or local compact CP",
        "timing_scope": "chunk timings exclude per-chunk oracle checks; diagnostic wall includes checks; warm selection has only candidate-hit guard; not training throughput",
        "packs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--cached-dataset", type=Path)
    parser.add_argument("--packs", type=int, default=16)
    parser.add_argument("--cp-size", type=int, default=16)
    parser.add_argument(
        "--ratio", type=int, choices=(1,), default=1, help="candidate scoring supports ratio 1 only"
    )
    parser.add_argument("--query-chunk", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.packs, args.cp_size, args.query_chunk, args.blocks) < 1:
        parser.error("counts must be positive")
    if not args.output.parent.is_dir():
        parser.error("output parent directory must exist")
    packs, provenance = _packs(args.cached_dataset, args.packs)
    report = _compile_only(packs, args) if args.compile_only else _gpu(packs, args)
    report.update(
        input_provenance=provenance,
        training_started=False,
        implementation_sha256=hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in ("packs", "geometry")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
