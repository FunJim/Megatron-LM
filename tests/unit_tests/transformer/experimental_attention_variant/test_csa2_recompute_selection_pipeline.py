# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Scoped strict CSA2 recompute-selection comparison through real CP2/PP2 schedules and NCCL payloads.

VPP2 exercises overlap/warmup; noninterleaved PP2 exercises the supported
uniform-full Gloo replay rendezvous. Native and real TE attention projections
are tested independently. Single-stage oracle tolerances remain unchanged;
same-topology off/observe/replay snapshots must be exactly equal, including
None gradients, auxiliary loss and optimizer-update parameter values.
"""

import faulthandler
import os
import sys

import pytest
import torch
import torch.distributed as dist

from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_experimental_attention_variant_module_spec,
)
from megatron.core.models.hybrid import hybrid_stack_adapter as checkpoint_runtime
from megatron.core.tensor_parallel import random as checkpoint_rng
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import csa2 as attention_runtime
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Indexer,
)
from megatron.core.transformer.experimental_attention_variant.csa2_recompute import (
    SelectionCheckpoint,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    DSv4HybridSelfAttention,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_context_parallel import (
    loss_tracker as loss_tracker,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_context_parallel import (
    test_cp_pp_vpp_matches_single_stage as run_pipeline_oracle,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_recompute import (
    cpu_checkpoint_rng as cpu_checkpoint_rng,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_recompute import (
    native_attention as native_attention,
)


class _RealTEAttention(DSv4HybridSelfAttention):
    def __init__(self, config, layer_number, pg_collection, **kwargs):
        spec = get_experimental_attention_variant_module_spec(config)
        kwargs.setdefault("attn_mask_type", AttnMaskType.causal)
        super().__init__(
            config, spec.submodules, layer_number, pg_collection=pg_collection, **kwargs
        )
        assert any(
            type(module).__module__.startswith("transformer_engine") for module in self.modules()
        )


@pytest.fixture(params=["native", "te"])
def pipeline_attention(request):
    if request.param == "native":
        return request.getfixturevalue("native_attention")
    if not torch.cuda.is_available():
        pytest.skip("Real TE attention requires CUDA")
    pytest.importorskip("transformer_engine")
    return _RealTEAttention


def _assert_exact(actual, expected, path="snapshot"):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected), path
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for name, value in expected.items():
            _assert_exact(actual[name], value, f"{path}.{name}")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (value, target) in enumerate(zip(actual, expected)):
            _assert_exact(value, target, f"{path}[{index}]")
    else:
        assert actual == expected, path


@pytest.mark.skipif(
    os.environ.get("CSA2_RECOMPUTE_SELECTION_RUN_PIPELINE") != "1", reason="Explicit CSA2_RECOMPUTE_SELECTION_RUN_PIPELINE=1 required"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("coefficient", [0.0, 0.3], ids=["aux-off", "aux-on"])
@pytest.mark.parametrize("case", ["vpp-uniform-overlap", "vpp-block-overlap", "pp-uniform-sync"])
def test_cp_pp_vpp_full_checkpoint_smoke(
    pipeline_attention, loss_tracker, monkeypatch, cpu_checkpoint_rng, case, dtype, coefficient
):
    mode = os.environ.get("CSA2_RECOMPUTE_SELECTION_PIPELINE_MODE", "all")
    modes = ("off", "observe", "replay") if mode == "all" else (mode,)
    assert all(value in ("off", "observe", "replay") for value in modes)
    if mode in ("observe", "replay"):
        modes = ("off", mode)
    method = "block" if "block" in case else "uniform"
    interleaved = case.startswith("vpp")
    owners, replayed, calls, selections, gathers = [], [], [], [], []
    original_attention = CompressedSparseAttention2.forward
    original_gather = attention_runtime.async_gather_from_sequence_parallel_region
    original_factory = checkpoint_runtime.selection_checkpoint_context_fn
    original_select = SelectionCheckpoint.select
    original_score = CSA2Indexer.forward_with_scores

    def factory(*args, **kwargs):
        context_fn = original_factory(*args, **kwargs)
        if context_fn is not None:
            owners.append(context_fn.__self__)
        return context_fn

    def select(owner, *args, **kwargs):
        if owner.phase == "replay" and not owner.fallback:
            replayed.append(owner)
        return original_select(owner, *args, **kwargs)

    def score(module, *args, **kwargs):
        calls.append(checkpoint_rng.is_checkpointing())
        return original_score(module, *args, **kwargs)

    def attention(module, *args, **kwargs):
        result = original_attention(module, *args, **kwargs)
        state = kwargs.get("csa2_state")
        if state is not None and state.global_indices is not None:
            candidates = state.candidates
            selections.append(
                (
                    module.layer_idx,
                    state.global_indices.detach().clone(),
                    None if candidates is None else candidates.indices.detach().clone(),
                    None if candidates is None else candidates.lengths.detach().clone(),
                )
            )
        return result

    def gather(tensor, *args, **kwargs):
        gathers.append((tuple(tensor.shape), tensor.dtype))
        return original_gather(tensor, *args, **kwargs)

    monkeypatch.setattr(CompressedSparseAttention2, "forward", attention)
    monkeypatch.setattr(attention_runtime, "async_gather_from_sequence_parallel_region", gather)
    monkeypatch.setattr(checkpoint_runtime, "selection_checkpoint_context_fn", factory)
    monkeypatch.setattr(SelectionCheckpoint, "select", select)
    monkeypatch.setattr(CSA2Indexer, "forward_with_scores", score)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(os.environ.get("CSA2_RECOMPUTE_SELECTION_TEST_DETERMINISTIC", "0") == "1")
    expected, expected_calls, expected_total_calls = None, None, None
    faulthandler.dump_traceback_later(90, file=sys.stderr)
    try:
        for current_mode in modes:
            monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", current_mode)
            snapshots = []
            owners.clear()
            replayed.clear()
            calls.clear()
            selections.clear()
            gathers.clear()
            torch.manual_seed(719)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(719)
            run_pipeline_oracle(
                pipeline_attention,
                loss_tracker,
                monkeypatch,
                (7, 8, 10) if interleaved else (7,),
                interleaved,
                interleaved,
                True,
                recompute=method,
                dtype=dtype,
                coefficient=coefficient,
                hybrid_recompute_sync=not interleaved,
                observer=snapshots.append,
            )
            counts = torch.tensor(
                [len(calls), len(replayed)],
                device="cuda" if torch.cuda.is_available() else "cpu",
                dtype=torch.int64,
            )
            dist.all_reduce(counts)
            total_calls, total_replayed = counts.tolist()
            assert len(snapshots) == 2
            result = {
                "iterations": snapshots,
                "selections": list(selections),
                "shared_gathers": list(gathers),
            }
            if expected is None:
                expected, expected_calls, expected_total_calls = result, len(calls), total_calls
            else:
                _assert_exact(result, expected)
            if current_mode == "off" or coefficient != 0:
                assert not owners and not replayed
                assert len(calls) == expected_calls
            else:
                assert owners
                assert all(
                    owner.finished and not owner.entries and owner.used_bytes == 0
                    for owner in owners
                )
                if current_mode == "observe":
                    assert len(calls) == expected_calls
                else:
                    assert len(calls) <= expected_calls
                    # Some PP stages contain only FFN/Reuse and have no selection
                    # owners. Require a real skip across the complete topology.
                    assert total_replayed > 0 and total_calls < expected_total_calls
    finally:
        faulthandler.cancel_dump_traceback_later()
        torch.use_deterministic_algorithms(deterministic)
