# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Strict CSA2 recompute-selection parity with real TE projections, native checkpoint and NCCL CP.

Run via torchrun with CSA2_RECOMPUTE_SELECTION_TEST_CP_SIZE equal to 1, 2, 4 or 8. Exact
verification requires CSA2_RECOMPUTE_SELECTION_TEST_DETERMINISTIC=1, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
and CUBLAS_WORKSPACE_CONFIG=:4096:8. Default kernel repeatability is checked
by leaving CSA2_RECOMPUTE_SELECTION_TEST_DETERMINISTIC unset. Neither mode relaxes tolerances.
No training loop, installed-package changes or fake adapters.
"""

import os

import pytest
import torch

from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_dsv4_stack_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.experimental_attention_variant import csa2 as csa2_runtime
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Indexer,
)
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import (
    _packed,
    _record_losses,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_dsv41 import _make_config


@pytest.fixture(scope="module")
def selection_gpu_groups():
    if "CSA2_RECOMPUTE_SELECTION_TEST_CP_SIZE" not in os.environ:
        pytest.skip("Explicit CSA2_RECOMPUTE_SELECTION_TEST_CP_SIZE required for scoped GPU validation")
    if not torch.cuda.is_available() or not HAVE_TE:
        pytest.skip("CSA2 recompute-selection real TE/NCCL verification requires CUDA and Transformer Engine")
    cp_size = int(os.environ.get("CSA2_RECOMPUTE_SELECTION_TEST_CP_SIZE", "1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert cp_size in (1, 2, 4, 8) and world_size % cp_size == 0
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(os.environ.get("CSA2_RECOMPUTE_SELECTION_TEST_DETERMINISTIC", "0") == "1")
        Utils.initialize_model_parallel(context_parallel_size=cp_size)
        model_parallel_cuda_manual_seed(1407)
        yield ProcessGroupCollection.use_mpu_process_groups()
    finally:
        Utils.destroy_model_parallel()
        torch.use_deterministic_algorithms(deterministic)


def _real_stack(groups, dtype, method, coefficient):
    config = _make_config(
        params_dtype=dtype,
        context_parallel_size=groups.cp.size(),
        cp_partition_mode="contiguous",
        sequence_packing_scheduler="dp_balanced",
        moe_token_dispatcher_type="alltoall",
        dsa_kernel_backend="none",
        dsa_indexer_precision="bf16",
        dsa_indexer_loss_coeff=coefficient,
        num_moe_experts=None,
        moe_ffn_hidden_size=None,
        moe_shared_expert_intermediate_size=None,
        moe_router_enable_expert_bias=False,
        ffn_hidden_size=48,
        activation_func_clamp_value=None,
        bias_activation_fusion=False,
        bias_dropout_fusion=False,
        recompute_granularity="full",
        recompute_method=method,
        recompute_num_layers=2,
    )
    stack = (
        HybridStack(
            config,
            hybrid_dsv4_stack_spec(config).submodules,
            layer_type_list=[Symbols.DS_ATTENTION] * config.num_layers,
            pg_collection=groups,
        )
        .cuda()
        .train()
    )
    # Confirm this test has not silently substituted native CPU Linear adapters.
    assert any(
        type(module).__module__.startswith("transformer_engine") for module in stack.modules()
    )
    return stack


def _snapshot_run(
    stack, batches, probes, mode, monkeypatch, selection_calls, gathers, indices, records
):
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
    stack.zero_grad(set_to_none=True)
    torch.manual_seed(701)
    torch.cuda.manual_seed_all(701)
    model_parallel_cuda_manual_seed(701)
    selection_calls.clear()
    gathers.clear()
    indices.clear()
    records.clear()
    xs = [x.detach().clone().requires_grad_() for x, _ in batches]
    outputs = [stack(x, None, packed_seq_params=params) for x, (_, params) in zip(xs, batches)]
    for output, probe in reversed(list(zip(outputs, probes))):
        (output.float() * probe).sum().backward()
    torch.cuda.synchronize()
    gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in stack.named_parameters()
    }
    nonempty = [
        gradient.double().square().sum() for gradient in gradients.values() if gradient is not None
    ]
    norm = torch.stack(nonempty).sum().sqrt()
    losses = torch.stack(
        [(output.float() * probe).sum().detach() for output, probe in zip(outputs, probes)]
    )
    return {
        "outputs": [output.detach().clone() for output in outputs],
        "input_grads": [x.grad.detach().clone() for x in xs],
        "grads": gradients,
        "norm": norm,
        "losses": losses,
        "cpu_rng": torch.get_rng_state().clone(),
        "cuda_rng": torch.cuda.get_rng_state().clone(),
        "calls": list(selection_calls),
        "gathers": list(gathers),
        "indices": list(indices),
        "aux_losses": [(record["layer_number"], record["loss"].clone()) for record in records],
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("coefficient", [0.0, 0.3], ids=["aux-off", "aux-on"])
def test_real_te_full_checkpoint_selection_parity(
    selection_gpu_groups, monkeypatch, dtype, method, coefficient
):
    groups = selection_gpu_groups
    stack = _real_stack(groups, dtype, method, coefficient)
    records = _record_losses(monkeypatch)
    selection_calls, gathers, indices = [], [], []
    original_select = CSA2Indexer.forward_with_scores
    original_gather = csa2_runtime.async_gather_from_sequence_parallel_region
    original_attention = CompressedSparseAttention2.forward

    def record_select(module, *args, **kwargs):
        selection_calls.append(id(module))
        return original_select(module, *args, **kwargs)

    def record_gather(tensor, *args, **kwargs):
        gathers.append((tuple(tensor.shape), tensor.dtype))
        return original_gather(tensor, *args, **kwargs)

    def record_attention(module, *args, **kwargs):
        result = original_attention(module, *args, **kwargs)
        state = kwargs.get("csa2_state")
        if state is not None and state.global_indices is not None:
            candidates = state.candidates
            indices.append(
                (
                    module.layer_idx,
                    state.global_indices.detach().clone(),
                    None if candidates is None else candidates.indices.detach().clone(),
                    None if candidates is None else candidates.lengths.detach().clone(),
                )
            )
        return result

    monkeypatch.setattr(CSA2Indexer, "forward_with_scores", record_select)
    monkeypatch.setattr(csa2_runtime, "async_gather_from_sequence_parallel_region", record_gather)
    monkeypatch.setattr(CompressedSparseAttention2, "forward", record_attention)
    batches, probes = [], []
    device = torch.device("cuda", torch.cuda.current_device())
    for length in (32, 48):
        params, _, valid = _packed([length - 3, 3], [length - 3, 3])
        for field in (
            "cu_seqlens_q",
            "cu_seqlens_kv",
            "cu_seqlens_q_padded",
            "cu_seqlens_kv_padded",
        ):
            value = getattr(params, field)
            if value is not None:
                setattr(params, field, value.to(device))
        params.cp_partition_mode = "contiguous"
        assert valid.numel() % groups.cp.size() == 0
        local = valid.numel() // groups.cp.size()
        x = torch.randn(local, 1, stack.config.hidden_size, device=device, dtype=dtype)
        batches.append((x, params))
        probes.append(torch.randn_like(x, dtype=torch.float32) * 0.01)
    reference = _snapshot_run(
        stack, batches, probes, "off", monkeypatch, selection_calls, gathers, indices, records
    )
    for mode in ("off", "observe", "replay"):
        actual = _snapshot_run(
            stack, batches, probes, mode, monkeypatch, selection_calls, gathers, indices, records
        )
        for field in ("outputs", "input_grads"):
            for value, expected in zip(actual[field], reference[field]):
                assert torch.equal(value, expected), (mode, field)
        assert actual["grads"].keys() == reference["grads"].keys()
        for name, expected in reference["grads"].items():
            value = actual["grads"][name]
            assert (value is None) == (expected is None), name
            if value is not None:
                assert torch.equal(value, expected), (
                    mode,
                    name,
                    (value.float() - expected.float()).abs().max().item(),
                )
        for field in ("norm", "losses", "cpu_rng", "cuda_rng"):
            assert torch.equal(actual[field], reference[field]), (mode, field)
        assert actual["gathers"] == reference["gathers"]
        assert len(actual["indices"]) == len(reference["indices"])
        for row, expected_row in zip(actual["indices"], reference["indices"]):
            assert row[0] == expected_row[0]
            for value, expected in zip(row[1:], expected_row[1:]):
                assert (value is None) == (expected is None)
                if value is not None:
                    assert torch.equal(value, expected)
        assert len(actual["aux_losses"]) == len(reference["aux_losses"])
        for (layer, value), (expected_layer, expected) in zip(
            actual["aux_losses"], reference["aux_losses"]
        ):
            assert layer == expected_layer and torch.equal(value, expected)
        if mode in ("off", "observe") or coefficient != 0:
            assert actual["calls"] == reference["calls"]
        else:
            assert 0 < len(actual["calls"]) < len(reference["calls"])
