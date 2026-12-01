# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real TopKRouter provenance regression; CPU experts do not emulate EP dispatch."""

import faulthandler
import os
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from megatron.core.tensor_parallel import random as checkpoint_runtime
from megatron.core.transformer.experimental_attention_variant import csa2_recompute as runtime
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Indexer,
)
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.router import TopKRouter
from tests.unit_tests.transformer.experimental_attention_variant import (
    test_csa2_pipeline as pipeline,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import _groups
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_pipeline import _config
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_recompute import (
    _full_config,
    cpu_checkpoint_rng,
    native_attention,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_recompute_selection import (
    _clone,
    assert_exact,
)


@pytest.fixture
def ensure_test_data():
    """This bounded CPU regression does not consume/download training test data."""


@pytest.fixture
def cpu_router(monkeypatch):
    """Change device allocation only; run the actual router and its original math."""
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    # Select the production Torch GEMM fallback, not a replacement gating function.
    monkeypatch.setattr(moe_utils, "te_general_gemm", None)
    classes = [TopKRouter]
    try:
        from mcore_bridge.model.modules.topk_router import TopKRouter as BridgeTopKRouter
    except ImportError:
        pass
    else:
        classes.append(BridgeTopKRouter)
    for router_type in classes:
        original = router_type._apply_expert_bias
        monkeypatch.setattr(
            router_type,
            "_apply_expert_bias",
            getattr(original, "_torchdynamo_orig_callable", original),
        )


def _router_config(dtype=torch.float32):
    return replace(
        _config(dtype, coefficient=0.0),
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_fusion=False,
        moe_input_jitter_eps=0.1,
        use_cpu_initialization=True,
    )


def _router(config=None, router_type=TopKRouter):
    config = config or _router_config()
    if isinstance(router_type, str):
        kind = router_type
        router_type = pytest.importorskip("mcore_bridge.model.modules.topk_router").TopKRouter
        if kind == "bridge-vl":
            config.moe_router_enable_vl_bias = True
            config.image_token_id = 3
    groups = _groups()
    groups.expt_tp = groups.tp_cp = groups.tp_dp_cp = groups.tp
    return router_type(config, pg_collection=groups, layer_number=1)


def _route(router, hidden):
    options = {}
    if getattr(router, "expert_bias_vl", None) is not None:
        ids = torch.zeros(hidden.shape[1], hidden.shape[0], dtype=torch.long, device=hidden.device)
        ids[:, ::2] = router.config.image_token_id
        options["input_ids"] = ids
    return router(hidden, **options)


@pytest.mark.usefixtures("cpu_router", "cpu_checkpoint_rng")
@pytest.mark.parametrize("mode", ["observe", "replay"])
@pytest.mark.parametrize("router_type", [TopKRouter, "bridge", "bridge-vl"])
def test_real_router_native_checkpoint_overlap(mode, router_type):
    """F0 F1 B0 F2 B1 B2: B0 changes a real grad-on-only router statistic."""
    torch.manual_seed(119)
    router = _router(router_type=router_type)
    group = nn.Module()
    group.router = router
    owners, outputs = [], []
    inputs = [torch.randn(7, 2, router.config.hidden_size, requires_grad=True) for _ in range(3)]

    def forward(x):
        probs, _ = _route(router, x)
        return probs.square()

    def run(index):
        owner = runtime.SelectionCheckpoint(mode, 1 << 20, (group,))
        owners.append(owner)
        outputs.append(
            checkpoint_runtime.checkpoint(forward, False, inputs[index], context_fn=owner.contexts)
        )

    run(0)
    run(1)
    saved = router.local_tokens_per_expert._version
    outputs[0].sum().backward()
    run(2)
    print(
        "F0 F1 B0 F2 B1: buffer router.local_tokens_per_expert version",
        saved,
        "->",
        router.local_tokens_per_expert._version,
        "identity/geometry unchanged; expert_bias version",
        router.expert_bias._version,
    )
    outputs[1].sum().backward()
    outputs[2].sum().backward()
    assert router.local_tokens_per_expert.sum().item() == 3 * 7 * 2 * router.topk
    assert all(owner.finished and not owner.entries and owner.used_bytes == 0 for owner in owners)
    assert all(x.grad is not None for x in inputs)
    assert runtime.selection_checkpoint() is None


class _InheritedTopKRouter(TopKRouter):
    """No overrides: exercise the isinstance contract needed by bridge subclasses."""


@pytest.mark.usefixtures("cpu_router", "cpu_checkpoint_rng")
@pytest.mark.parametrize("router_type", [TopKRouter, _InheritedTopKRouter, "bridge", "bridge-vl"])
@pytest.mark.parametrize(
    "mutation,name,field",
    [
        ("replace", "local_tokens_per_expert", "identity"),
        ("resize", "local_tokens_per_expert", "geometry"),
        ("dtype", "local_tokens_per_expert", "geometry"),
        ("delete", "local_tokens_per_expert", "membership"),
        ("persistent", "local_tokens_per_expert", "version"),
        ("expert_bias", "expert_bias", "version"),
        ("weight", "weight", "version"),
        ("other_counter", "other.local_tokens_per_expert", "version"),
        ("other_buffer", "semantic", "version"),
        ("semantic_alias", "other.semantic_alias", "version"),
    ],
)
def test_router_mutation_defense(router_type, mutation, name, field):
    router = _router(router_type=router_type)
    group = nn.Module()
    group.router = router
    group.other = nn.Module()
    group.other.register_buffer("local_tokens_per_expert", torch.zeros(4), persistent=False)
    group.register_buffer("semantic", torch.ones(4), persistent=False)
    if mutation == "semantic_alias":
        # A semantic alias must retain strict protection even when the router's
        # registration is enumerated first and its counter version is exempt.
        group.other.register_buffer("semantic_alias", router.local_tokens_per_expert)
        assert group.other.semantic_alias is router.local_tokens_per_expert
    owner = runtime.SelectionCheckpoint("replay", 1 << 20, (group,))
    replay_calls = []

    def forward(x):
        if torch.is_grad_enabled():
            replay_calls.append(True)
        return _route(router, x)[0].square()

    x = torch.randn(7, 2, router.config.hidden_size, requires_grad=True)
    output = checkpoint_runtime.checkpoint(forward, False, x, context_fn=owner.contexts)
    with torch.no_grad():
        if mutation == "replace":
            router.local_tokens_per_expert = router.local_tokens_per_expert.clone()
        elif mutation == "resize":
            router.local_tokens_per_expert.resize_(2, 2)
        elif mutation == "dtype":
            router.local_tokens_per_expert.data = router.local_tokens_per_expert.to(torch.float64)
        elif mutation == "delete":
            del router.local_tokens_per_expert
        elif mutation == "persistent":
            router._non_persistent_buffers_set.remove("local_tokens_per_expert")
            router.local_tokens_per_expert.add_(1)
        elif mutation == "expert_bias":
            router.expert_bias.add_(1)
        elif mutation == "weight":
            router.weight.add_(1)
        elif mutation == "other_counter":
            group.other.local_tokens_per_expert.add_(1)
        elif mutation == "semantic_alias":
            group.other.semantic_alias.add_(1)
        else:
            group.semantic.add_(1)
    with pytest.raises(RuntimeError, match="checkpoint group.*provenance mismatch") as error:
        output.sum().backward()
    assert name in str(error.value)
    assert field in str(error.value)
    assert not replay_calls  # Reject before any changed routing/projection can execute.
    assert owner.finished and owner.group_versions is None and not owner.entries
    assert owner.used_bytes == 0 and runtime.selection_checkpoint() is None


@pytest.mark.usefixtures("cpu_router")
@pytest.mark.parametrize("router_type", [TopKRouter, _InheritedTopKRouter, "bridge", "bridge-vl"])
def test_router_inplace_statistics_allowed(router_type):
    router = _router(router_type=router_type)
    group = nn.Module()
    group.router = router
    owner = runtime.SelectionCheckpoint("replay", 1 << 20, (group,))
    forward, replay = owner.contexts()
    with forward, torch.no_grad():
        _route(router, torch.randn(7, 2, router.config.hidden_size))
    counter = router.local_tokens_per_expert
    assert counter.sum().item() == 0
    saved_identity, saved_geometry = id(counter), runtime._geometry(counter)
    strict = runtime._module_versions(router)
    # Use the actual grad-on routing path, not synthetic counter mutation alone.
    _route(router, torch.randn(7, 2, router.config.hidden_size))
    assert counter.sum().item() == 7 * 2 * router.topk
    assert runtime._module_versions(router) != strict  # Per-selection remains strict.
    assert id(counter) == saved_identity and runtime._geometry(counter) == saved_geometry
    with replay:
        pass
    assert owner.finished and not owner.entries and owner.used_bytes == 0


@pytest.fixture
def singleton_gloo(tmp_path):
    """Use real all_reduce for the production expert-bias update, without GPUs."""
    created = not dist.is_initialized()
    if created:
        dist.init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'router-update'}", rank=0, world_size=1
        )
    if dist.get_world_size() != 1:
        pytest.skip("CPU exact parity uses a singleton process group")
    yield dist.group.WORLD
    if created:
        dist.destroy_process_group()


class _CPUExperts(nn.Module):
    """Small local expert fixture with a real router; no NCCL/permutation/EP claim."""

    def __init__(self, config, **kwargs):
        super().__init__()
        self.router = _router(config)
        self.experts = nn.ModuleList(
            nn.Linear(config.hidden_size, config.hidden_size, dtype=config.params_dtype)
            for _ in range(config.num_moe_experts)
        )

    def forward(self, hidden_states, **kwargs):
        probs, routing_map = self.router(hidden_states)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        output = torch.zeros_like(flat, dtype=probs.dtype)
        for index, expert in enumerate(self.experts):
            selected = routing_map[:, index]
            output[selected] = output[selected] + (
                expert(flat[selected]).tanh() * probs[selected, index, None]
            )
        return output.to(hidden_states.dtype).view_as(hidden_states), None


def _native_moe_snapshot(monkeypatch, attention, mode, method, dtype, update_group):
    with monkeypatch.context() as patch:
        patch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
        patch.setattr(pipeline, "_FFN", _CPUExperts)
        torch.manual_seed(671)
        config = _full_config(replace(_router_config(dtype), hidden_dropout=0.3), method, 12)
        stack = pipeline._stack(config, attention=attention)
        optimizer = torch.optim.SGD(stack.parameters(), lr=0.07, momentum=0.2)
        owners, selections, routes, iterations, counts = [], [], [], [], Counter()
        original_contexts = runtime.SelectionCheckpoint.contexts
        original_selection = CSA2Indexer.forward_with_scores
        original_attention = CompressedSparseAttention2._shared_global_attention
        original_router = TopKRouter.forward

        def contexts(owner):
            owners.append(owner)
            return original_contexts(owner)

        def selection(*args, **kwargs):
            counts["selection"] += 1
            return original_selection(*args, **kwargs)

        def shared(module, *args, **kwargs):
            result = original_attention(module, *args, **kwargs)
            candidates = args[2].candidates
            selections.append(
                (
                    module.layer_idx,
                    _clone(result[1]),
                    (
                        None
                        if candidates is None
                        else (
                            _clone(candidates.indices),
                            _clone(candidates.lengths),
                            candidates.block_size,
                        )
                    ),
                )
            )
            return result

        def routing(module, *args, **kwargs):
            result = original_router(module, *args, **kwargs)
            routes.append((_clone(result[0]), _clone(result[1])))
            return result

        patch.setattr(runtime.SelectionCheckpoint, "contexts", contexts)
        patch.setattr(CSA2Indexer, "forward_with_scores", selection)
        patch.setattr(CompressedSparseAttention2, "_shared_global_attention", shared)
        patch.setattr(TopKRouter, "forward", routing)
        routers = [module for module in stack.modules() if isinstance(module, TopKRouter)]
        assert len(routers) == 6
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            inputs = [
                torch.randn(9, 2, config.hidden_size, dtype=dtype, requires_grad=True)
                for _ in range(3)
            ]
            outputs, losses, rng_events, statistics = [], [], [], []

            def record_event():
                rng_events.append(torch.get_rng_state().clone())
                statistics.append([_clone(router.local_tokens_per_expert) for router in routers])

            def forward(index):
                output = stack(inputs[index], None)
                outputs.append(_clone(output))
                losses.append(output.float().square().mean())
                record_event()

            def backward(index):
                rng_before = torch.get_rng_state().clone()
                losses[index].backward()
                assert torch.equal(torch.get_rng_state(), rng_before)
                record_event()

            forward(0)
            forward(1)
            backward(0)
            forward(2)
            backward(1)
            backward(2)
            gradients = {name: _clone(param.grad) for name, param in stack.named_parameters()}
            assert any(value is None for value in gradients.values())
            assert all(router.weight.grad is not None for router in routers)
            assert all(
                router.local_tokens_per_expert.sum().item() == 3 * 9 * 2 * 2 for router in routers
            )
            bias_before = [_clone(router.expert_bias) for router in routers]
            optimizer.step()
            with torch.no_grad():
                for router in routers:
                    updated = moe_utils.get_updated_expert_bias(
                        router.local_tokens_per_expert,
                        router.expert_bias,
                        config.moe_router_bias_update_rate,
                        tp_dp_cp_group=update_group,
                    )
                    router.expert_bias.copy_(updated)
                    router.local_tokens_per_expert.zero_()
            assert any(
                not torch.equal(before, router.expert_bias)
                for before, router in zip(bias_before, routers)
            )
            iterations.append(
                dict(
                    outputs=outputs,
                    losses=[_clone(value) for value in losses],
                    gradients=gradients,
                    input_gradients=[_clone(x.grad) for x in inputs],
                    rng_events=rng_events,
                    statistics=statistics,
                    parameters={name: _clone(param) for name, param in stack.named_parameters()},
                    optimizer=deepcopy(optimizer.state_dict()),
                    expert_bias=[_clone(router.expert_bias) for router in routers],
                    counter_after=[_clone(router.local_tokens_per_expert) for router in routers],
                )
            )
        assert all(
            owner.finished and not owner.entries and owner.used_bytes == 0 for owner in owners
        )
        assert runtime.selection_checkpoint() is None
        return dict(iterations=iterations, selections=selections, routing=routes), counts, owners


@pytest.mark.usefixtures("cpu_router", "cpu_checkpoint_rng")
@pytest.mark.parametrize("mode", ["observe", "replay"])
@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_attention_real_router_exact_overlap(
    monkeypatch, native_attention, singleton_gloo, mode, method, dtype
):
    """Two optimizer/bias updates with native CSA2 and F0 F1 B0 F2 B1 B2."""
    expected, off, _ = _native_moe_snapshot(
        monkeypatch, native_attention, "off", method, dtype, singleton_gloo
    )
    actual, enabled, owners = _native_moe_snapshot(
        monkeypatch, native_attention, mode, method, dtype, singleton_gloo
    )
    assert_exact(actual, expected)
    assert owners
    if mode == "observe":
        assert enabled["selection"] == off["selection"]
    else:
        assert 0 < enabled["selection"] < off["selection"]


@pytest.mark.usefixtures("cpu_router", "cpu_checkpoint_rng")
def test_bridge_vl_bias_remains_semantic():
    router = _router(router_type="bridge-vl")
    owner = runtime.SelectionCheckpoint("replay", 1 << 20, (router,))
    x = torch.randn(7, 2, router.config.hidden_size, requires_grad=True)
    output = checkpoint_runtime.checkpoint(
        lambda hidden: _route(router, hidden)[0], False, x, context_fn=owner.contexts
    )
    with torch.no_grad():
        router.expert_bias_vl.add_(0.1)
    with pytest.raises(RuntimeError, match="expert_bias_vl.*version"):
        output.sum().backward()
    assert owner.finished and owner.used_bytes == 0 and runtime.selection_checkpoint() is None


def _device_rng_snapshot():
    return dict(
        cpu=torch.get_rng_state().clone(),
        cuda=torch.cuda.get_rng_state().clone(),
        tracker={
            name: state.clone()
            for name, state in checkpoint_runtime.get_cuda_rng_tracker().get_states().items()
        },
    )


def _real_moe_pipeline_snapshot(monkeypatch, attention, mode, method, dtype, groups):
    """Same-topology oracle: do not apply dense CP reductions to EP-sharded experts."""
    from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.pipeline_parallel.pipeline_payload import (
        PipelineDataIterator,
        PipelinePayloadPlan,
    )
    from megatron.core.pipeline_parallel.schedules import (
        forward_backward_pipelining_with_interleaving,
    )
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from tests.unit_tests.transformer.experimental_attention_variant import (
        test_csa2_context_parallel as cp_oracle,
    )
    from tests.unit_tests.transformer.experimental_attention_variant import (
        test_csa2_distributed_pipeline as pp_oracle,
    )

    with monkeypatch.context() as patch:
        patch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
        patch.setattr(
            pp_oracle,
            "_FFN",
            get_mlp_module_spec(use_te=False, num_experts=4, moe_grouped_gemm=False),
        )
        config = _full_config(
            replace(
                _router_config(dtype),
                context_parallel_size=2,
                pipeline_model_parallel_size=2,
                virtual_pipeline_model_parallel_size=2,
                expert_model_parallel_size=2,
                expert_tensor_parallel_size=1,
                microbatch_group_size_per_vp_stage=2,
                pipeline_dtype=dtype,
                overlap_p2p_comm=True,
                batch_p2p_comm=False,
                overlap_p2p_comm_warmup_flush=True,
                deallocate_pipeline_outputs=True,
                cp_partition_mode="contiguous",
                sequence_packing_scheduler="dp_balanced",
                moe_token_dispatcher_type="alltoall",
                moe_ffn_hidden_size=64,
                moe_grouped_gemm=False,
                cross_entropy_loss_fusion=False,
                hidden_dropout=0.1,
            ),
            method,
            2,
        )
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(719)
        checkpoint_runtime.model_parallel_cuda_manual_seed(719, force_reset_rng=True)
        rank = groups.pp.rank()
        pattern = pipeline._pattern((7, 8, 10))
        models = [
            pp_oracle._model(
                config,
                groups,
                pattern,
                rank == 0 and vp == 0,
                rank == 1 and vp == 1,
                device,
                vp_stage=vp,
                attention=attention,
            )
            for vp in range(2)
        ]
        moe_modules = [
            module for model in models for module in model.modules() if isinstance(module, MoELayer)
        ]
        assert moe_modules and all(module.ep_group.size() == 2 for module in moe_modules)
        assert all(module.num_local_experts == 2 for module in moe_modules)
        routers = [module.router for module in moe_modules]
        parameters = [parameter for model in models for parameter in model.parameters()]
        optimizer = torch.optim.SGD(parameters, lr=0.03, momentum=0.2)
        owners, selections, routing, iterations, counts = [], [], [], [], Counter()
        original_contexts = runtime.SelectionCheckpoint.contexts
        original_selection = CSA2Indexer.forward_with_scores
        original_shared = CompressedSparseAttention2._shared_global_attention
        original_router = TopKRouter.forward

        def contexts(owner):
            owners.append(owner)
            return original_contexts(owner)

        def selection(*args, **kwargs):
            counts["selection"] += 1
            return original_selection(*args, **kwargs)

        def shared(module, *args, **kwargs):
            result = original_shared(module, *args, **kwargs)
            candidates = args[2].candidates
            selections.append(
                (
                    module.layer_idx,
                    _clone(result[1]),
                    (
                        None
                        if candidates is None
                        else (
                            _clone(candidates.indices),
                            _clone(candidates.lengths),
                            candidates.block_size,
                        )
                    ),
                )
            )
            return result

        def route(module, *args, **kwargs):
            result = original_router(module, *args, **kwargs)
            routing.append((_clone(result[0]), _clone(result[1])))
            return result

        patch.setattr(runtime.SelectionCheckpoint, "contexts", contexts)
        patch.setattr(CSA2Indexer, "forward_with_scores", selection)
        patch.setattr(CompressedSparseAttention2, "_shared_global_attention", shared)
        patch.setattr(TopKRouter, "forward", route)
        batches, generator = [], torch.Generator().manual_seed(718)
        for case in ("boundary", "ragged", "boundary", "ragged"):
            params, _, valid = cp_oracle._sharing_batch(case, device)
            params.cp_partition_mode = "contiguous"
            tokens = torch.randint(0, 32, (1, valid.numel()), generator=generator).to(device)
            labels = torch.randint(0, 32, tokens.shape, generator=generator).to(device)
            batches.append((tokens, labels, valid.unsqueeze(0), params))
        local_rows = batches[0][0].shape[1] // groups.cp.size()
        rows = slice(groups.cp.rank() * local_rows, (groups.cp.rank() + 1) * local_rows)
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            outputs, losses = [], []

            def forward_step(iterator, stage):
                tokens, labels, valid, params = next(iterator)
                output = stage(
                    tokens[:, rows] if stage.pre_process else None,
                    None,
                    None,
                    labels=labels[:, rows] if stage.post_process else None,
                    packed_seq_params=params if stage.pre_process else None,
                )

                def loss_func(value):
                    outputs.append(_clone(value))
                    loss = (value.float() * valid[:, rows]).sum() / valid.sum().clamp_min(1)
                    logged = loss.detach().clone()
                    dist.all_reduce(logged, group=groups.cp)
                    losses.append(logged)
                    return loss, {"loss": logged}

                return output, loss_func

            def prepare(iterator, stage, num_microbatches, *, forward_only):
                inputs, incoming, outgoing = [], [], []
                for _ in range(num_microbatches):
                    batch = next(iterator)
                    recv, send = stage.pipeline_payload_spec(
                        local_rows, 1, batch[-1], requires_grad=True
                    )
                    inputs.append(batch)
                    incoming.append(recv)
                    outgoing.append(send)
                return PipelineDataIterator(
                    inputs, PipelinePayloadPlan(tuple(incoming), tuple(outgoing))
                )

            forward_step.prepare_pipeline_inputs = prepare
            forward_backward_pipelining_with_interleaving(
                forward_step_func=forward_step,
                data_iterator=[iter(batches) for _ in models],
                model=models,
                num_microbatches=len(batches),
                seq_length=32,
                micro_batch_size=1,
                forward_only=False,
                p2p_communicator=P2PCommunicator(groups.pp, config),
                pg_collection=groups,
            )
            for parameter in parameters:
                if parameter.grad is not None:
                    replica_group = (
                        groups.dp_cp if getattr(parameter, "allreduce", True) else groups.expt_dp
                    )
                    dist.all_reduce(parameter.grad, group=replica_group)
                    parameter.grad.div_(replica_group.size())
            snapshot = dict(
                outputs=outputs,
                losses=losses,
                gradients=[
                    {name: _clone(p.grad) for name, p in model.named_parameters()}
                    for model in models
                ],
                rng=_device_rng_snapshot(),
                statistics=[_clone(router.local_tokens_per_expert) for router in routers],
            )
            assert all(router.local_tokens_per_expert.sum().item() > 0 for router in routers)
            optimizer.step()
            with torch.no_grad():
                for router in routers:
                    router.expert_bias.copy_(
                        moe_utils.get_updated_expert_bias(
                            router.local_tokens_per_expert,
                            router.expert_bias,
                            config.moe_router_bias_update_rate,
                            tp_dp_cp_group=groups.tp_dp_cp,
                        )
                    )
                    router.local_tokens_per_expert.zero_()
            snapshot.update(
                parameters=[
                    {name: _clone(p) for name, p in model.named_parameters()} for model in models
                ],
                expert_bias=[_clone(router.expert_bias) for router in routers],
                optimizer=deepcopy(optimizer.state_dict()),
            )
            iterations.append(snapshot)
        assert all(
            owner.finished and not owner.entries and owner.used_bytes == 0 for owner in owners
        )
        assert runtime.selection_checkpoint() is None
        return dict(iterations=iterations, selections=selections, routing=routing), counts, owners


@pytest.mark.skipif(
    os.environ.get("CSA2_RECOMPUTE_SELECTION_RUN_MOE_GPU") != "1", reason="Explicit CSA2_RECOMPUTE_SELECTION_RUN_MOE_GPU=1 required"
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real MoE CP2/PP2/EP2 requires CUDA")
@pytest.mark.parametrize("method", ["uniform", "block"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_gpu_real_moe_cp2_pp2_ep2_exact_overlap(monkeypatch, native_attention, method, dtype):
    """Four-rank real VPP2 schedule, native attention, real MoE/all-to-all experts.

    This is exact same-topology off/observe/replay validation, not the existing
    dense FFN single-stage oracle (its CP reduction is invalid for EP shards).
    """
    from megatron.core.process_groups_config import ProcessGroupCollection
    from tests.unit_tests.test_utilities import Utils

    assert int(os.environ.get("WORLD_SIZE", "1")) == 4, "Use torchrun --nproc-per-node=4"
    Utils.initialize_model_parallel(
        context_parallel_size=2,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
    )
    groups = ProcessGroupCollection.use_mpu_process_groups()
    assert groups.cp.size() == groups.pp.size() == groups.ep.size() == 2
    complete = False
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    faulthandler.dump_traceback_later(90, file=sys.stderr)
    try:
        expected = off_count = None
        for mode in ("off", "observe", "replay"):
            result, calls, owners = _real_moe_pipeline_snapshot(
                monkeypatch, native_attention, mode, method, dtype, groups
            )
            count = torch.tensor(
                [calls["selection"], len(owners)], device="cuda", dtype=torch.int64
            )
            dist.all_reduce(count)
            if mode == "off":
                expected, off_count = result, count[0].item()
                assert count[1].item() == 0
            else:
                assert_exact(result, expected)
                assert count[1].item() > 0
                if mode == "observe":
                    assert count[0].item() == off_count
                else:
                    assert 0 < count[0].item() < off_count
        complete = True
    finally:
        faulthandler.cancel_dump_traceback_later()
        torch.use_deterministic_algorithms(deterministic)
        if complete:
            Utils.destroy_model_parallel()
