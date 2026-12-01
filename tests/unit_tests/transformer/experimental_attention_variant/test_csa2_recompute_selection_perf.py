# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in production-geometry CSA2 recompute-selection/checkpoint microbenchmark.

Projected BF16 inputs and CP16 metadata are synthetic. The real CSA2 shared
selection hook and native checkpoint run; TE projections, attention, CP
collectives and a complete training step are deliberately outside this timer.
Run with CSA2_RECOMPUTE_SELECTION_RUN_PERF=1 and -s. No absolute performance acceptance thresholds.
"""

import json
import os
import statistics
import time
from contextlib import nullcontext
from types import MethodType

import pytest
import torch

from megatron.core.models.hybrid import hybrid_stack_adapter as checkpoint_runtime
from megatron.core.models.hybrid.hybrid_stack_adapter import (
    HybridStackForwardContext,
    checkpointed_hybrid_forward,
)
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2State,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
    CSA2THDLayout,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import _groups
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_native_chunking import (
    _indexer,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_dsv41 import _make_config


class _ProjectedSelectionLayer(torch.nn.Module):
    def __init__(self, core, qr):
        super().__init__()
        self.core = core
        self.qr = qr
        self.layer_number = 1
        self.calls = 0
        self.last_indices = None
        self.last_candidates = None

    def forward(self, hidden, context):
        kv, indices, _ = self.core._shared_global_attention(
            hidden, self.qr, context.cross_layer_state
        )
        self.last_indices = indices
        self.last_candidates = context.cross_layer_state.candidates
        factor = indices[:, :1].clamp_min(0).to(torch.float32).unsqueeze(-1) * 1e-8 + 1
        return hidden * factor + kv.mean() * 1e-8


@pytest.mark.skipif(os.environ.get("CSA2_RECOMPUTE_SELECTION_RUN_PERF") != "1", reason="Explicit CSA2_RECOMPUTE_SELECTION_RUN_PERF=1 required")
def test_production_geometry_selection_checkpoint_benchmark(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("H200/CUDA benchmark")
    tokens, keys = 8192, 65536
    torch.manual_seed(142)
    prefix = torch.tensor([0, keys * 2], device="cuda", dtype=torch.int32)
    layout = CSA2THDLayout(
        tokens,
        keys * 2,
        prefix,
        prefix,
        torch.zeros(tokens, device="cuda", dtype=torch.int64),
        torch.arange(keys * 2 - tokens, keys * 2, device="cuda"),
        torch.ones(tokens, device="cuda", dtype=torch.bool),
        cp_rank=15,
        cp_size=16,
    )
    compressed = layout.for_compression(2)
    assert compressed.capacity == keys
    indexer = _indexer(2).cuda()
    indexer.n_heads, indexer.head_dim, indexer.topk = 32, 128, 512
    indexer.config.csa_query_chunk_size = 128
    indexer.config.csa2_candidate_topk_blocks = 2048
    indexer.config.csa2_candidate_block_size = 8
    q = torch.randn(tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(keys, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16)
    q[::17] = 0
    core = CompressedSparseAttention2.__new__(CompressedSparseAttention2)
    torch.nn.Module.__init__(core)
    core.config = indexer.config
    core.layer_idx = core.index_source_layer = 21
    core.kv_source_layer = 20
    core.is_kv_source = core.uses_candidates = core.use_fused_kernels = False
    core.is_index_source = core.is_candidate_source = True
    core.compress_ratio = 2
    core.pg_collection = _groups()
    core.rotary_pos_emb = None
    core.indexer = indexer
    layer = _ProjectedSelectionLayer(core, torch.zeros(tokens, 1, 1, device="cuda"))
    layers = torch.nn.ModuleList([layer])

    def projected_forward(module, *args, **kwargs):
        layer.calls += 1
        selected, candidates = module._select_projected_chunks(
            q,
            k,
            w,
            candidates=None,
            thd_layout=layout,
            compressed_layout=compressed,
            return_candidates=True,
        )
        return selected, None, candidates

    indexer.forward_with_scores = MethodType(projected_forward, indexer)
    config = _make_config(
        dsa_indexer_loss_coeff=0.0,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )
    holders = []
    original_factory = checkpoint_runtime.selection_checkpoint_context_fn

    def record_factory(*args, **kwargs):
        factory = original_factory(*args, **kwargs)
        if factory is not None:
            holders.append(factory.__self__)
        return factory

    monkeypatch.setattr(checkpoint_runtime, "selection_checkpoint_context_fn", record_factory)
    golden = None

    def run(mode):
        nonlocal golden
        monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
        layer.calls = 0
        holders.clear()
        hidden = torch.ones(tokens, 1, 1, device="cuda", requires_grad=True)
        kv = torch.ones(keys, 1, 1, device="cuda", requires_grad=True)
        state = CSA2State(
            global_kv=kv,
            indexer_k=k.unsqueeze(1),
            kv_source_layer=20,
            thd_layout=layout,
            compressed_layout=compressed,
        )
        context = HybridStackForwardContext(cross_layer_state=state)
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        begin, forward_done, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        wall = time.perf_counter()
        begin.record()
        output = checkpointed_hybrid_forward(
            config,
            layers,
            hidden,
            context,
            tp_group=core.pg_collection.tp,
            quantization_context=lambda *_: nullcontext(),
            layer_forward=lambda layer, hidden, working: layer(hidden, working),
        )
        forward_done.record()
        cache_bytes = sum(holder.used_bytes for holder in holders)
        output.sum().backward()
        end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - wall) * 1000
        peak = torch.cuda.max_memory_allocated() - initial
        values = (
            layer.last_indices,
            layer.last_candidates.indices,
            layer.last_candidates.lengths,
            output.detach(),
            hidden.grad,
            kv.grad,
        )
        if golden is None:
            golden = tuple(value.clone() for value in values)
        else:
            assert all(torch.equal(value, expected) for value, expected in zip(values, golden))
        assert layer.calls == (1 if mode == "replay" else 2)
        assert all(
            holder.finished and not holder.entries and holder.used_bytes == 0 for holder in holders
        )
        return {
            "mode": mode,
            "forward_ms": begin.elapsed_time(forward_done),
            "backward_ms": forward_done.elapsed_time(end),
            "cuda_ms": begin.elapsed_time(end),
            "wall_ms": wall_ms,
            "peak_delta_bytes": peak,
            "cache_bytes": cache_bytes,
            "selection_calls": layer.calls,
        }

    for mode in ("off", "observe", "replay"):
        run(mode)
    samples = []
    for trial in range(7):
        order = ("off", "replay") if trial % 2 == 0 else ("replay", "off")
        samples.extend(run(mode) for mode in order)
    summaries = {}
    for mode in ("off", "replay"):
        records = [row for row in samples if row["mode"] == mode]
        summaries[mode] = {
            name: statistics.median(row[name] for row in records)
            for name in (
                "forward_ms",
                "backward_ms",
                "cuda_ms",
                "wall_ms",
                "peak_delta_bytes",
                "cache_bytes",
            )
        }
    report = {
        "device": torch.cuda.get_device_name(),
        "tokens": tokens,
        "compressed_keys": keys,
        "heads": 32,
        "head_dim": 128,
        "topk": 512,
        "chunk_rows": 128,
        "candidate_blocks": 2048,
        "candidate_block_size": 8,
        "cp_metadata_size": 16,
        "fusion": os.environ.get("MCORE_CSA2_INDEXER_FUSION", "0"),
        "strict_indices_candidates_output_input_and_kv_gradients": True,
        "limitations": __doc__,
        "samples": samples,
        "medians": summaries,
    }
    print("CSA2_RECOMPUTE_SELECTION_PERF_RESULT=" + json.dumps(report, sort_keys=True), flush=True)
