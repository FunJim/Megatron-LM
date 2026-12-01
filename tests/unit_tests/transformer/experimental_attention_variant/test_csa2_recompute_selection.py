# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Strict off/observe/replay parity using real native CPU attention and checkpointing."""

from collections import Counter
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import random as checkpoint_runtime
from megatron.core.transformer.experimental_attention_variant import csa2 as indexer_runtime
from megatron.core.transformer.experimental_attention_variant import csa2_recompute as runtime
from megatron.core.transformer.experimental_attention_variant.csa2 import (
    CompressedSparseAttention2,
    CSA2Compressor,
    CSA2Indexer,
    CSA2State,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2 import (
    _packed,
    _record_losses,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_pipeline import (
    _config,
    _run_chunks,
    _stack,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_recompute import (
    _full_config,
    _stacks,
    cpu_checkpoint_rng,
    native_attention,
)


def _clone(tensor):
    return None if tensor is None else tensor.detach().clone()


def assert_exact(left, right):
    """Compare tensor values and None gradients without tolerance or zero substitution."""
    if isinstance(left, torch.Tensor):
        assert (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and torch.equal(left, right)
        )
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_exact(a, b)
    else:
        assert left == right


def run_selection_case(
    monkeypatch,
    attention,
    mode,
    *,
    dtype=torch.float32,
    layout="sbhd",
    method="uniform",
    count=3,
    cuts=(),
    coefficient=0.0,
    full=True,
    objective="hidden",
    short=False,
    max_bytes=None,
):
    """Reusable native parity probe: two outstanding microbatches, every gradient and RNG.

    GPU/CP callers can reuse assert_exact and the result schema, replacing only
    stack construction/input placement with their process-group-specific fixture.
    """
    with monkeypatch.context() as patch:
        patch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
        if max_bytes is not None:
            patch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION_MAX_BYTES", str(max_bytes))
        torch.manual_seed(729)
        config = replace(_config(dtype, coefficient), hidden_dropout=0.3)
        reference = _stack(config, attention=attention)
        config = _full_config(config, method, count) if full else config
        stacks, plan = _stacks(reference, config, cuts, layout, attention)
        counts, snapshots, owners = Counter(), [], []
        losses = _record_losses(patch)
        original_selection = CSA2Indexer.forward_with_scores
        original_compressor = CSA2Compressor.forward
        original_keys = CSA2Indexer.project_keys
        original_shared = CompressedSparseAttention2._shared_global_attention
        original_contexts = runtime.SelectionCheckpoint.contexts

        def selection(*args, **kwargs):
            counts["selection"] += 1
            cache = runtime.selection_checkpoint()
            counts["selection_" + (cache.phase if cache else "legacy")] += 1
            return original_selection(*args, **kwargs)

        def compressor(*args, **kwargs):
            counts["compressor"] += 1
            return original_compressor(*args, **kwargs)

        def keys(*args, **kwargs):
            counts["keys"] += 1
            return original_keys(*args, **kwargs)

        def shared(module, x, qr, state, **kwargs):
            result = original_shared(module, x, qr, state, **kwargs)
            candidates = state.candidates
            snapshots.append(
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

        def contexts(owner):
            owners.append(owner)
            return original_contexts(owner)

        patch.setattr(CSA2Indexer, "forward_with_scores", selection)
        patch.setattr(CSA2Compressor, "forward", compressor)
        patch.setattr(CSA2Indexer, "project_keys", keys)
        patch.setattr(CompressedSparseAttention2, "_shared_global_attention", shared)
        patch.setattr(runtime.SelectionCheckpoint, "contexts", contexts)
        params, shape = None, (1, 1) if short else (9, 2)
        if layout == "thd":
            params, _, valid = _packed([1, 4, 0, 2], [2, 5, 0, 4], tail=3)
            shape = (valid.numel(), 1)
        inputs = [
            torch.randn(*shape, config.hidden_size, dtype=dtype, requires_grad=True)
            for _ in range(2)
        ]
        outputs, objectives = [], []
        for x in inputs:
            if objective == "hidden":
                output, _ = _run_chunks(stacks, plan, x, params)
                value = output.float().square().mean()
            else:
                output = stacks[0](x, None, packed_seq_params=params)
                index = output.boundary.field_names.index(objective)
                value = output.tensors[index].float().square().sum()
                output = output.tensors[0]
            outputs.append(_clone(output))
            objectives.append(value)
        forward_rng = torch.get_rng_state().clone()
        for value in reversed(objectives):
            value.backward()
            assert torch.equal(torch.get_rng_state(), forward_rng)
        gradients = {
            f"{i}.{name}": _clone(parameter.grad)
            for i, stack in enumerate(stacks)
            for name, parameter in stack.named_parameters()
        }
        norm = (
            torch.stack([g.float().square().sum() for g in gradients.values() if g is not None])
            .sum()
            .sqrt()
        )
        result = dict(
            outputs=outputs,
            loss=[_clone(v) for v in objectives],
            gradients=gradients,
            input_gradients=[_clone(x.grad) for x in inputs],
            norm=norm,
            rng=torch.get_rng_state().clone(),
            selections=snapshots,
            aux_loss=[_clone(item["loss"]) for item in losses],
        )
        assert runtime.selection_checkpoint() is None
        assert all(
            owner.finished and not owner.entries and owner.used_bytes == 0 for owner in owners
        )
        return result, counts, owners


@pytest.mark.usefixtures("cpu_checkpoint_rng")
@pytest.mark.parametrize("mode", ["observe", "replay"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["sbhd", "thd"])
@pytest.mark.parametrize(
    "method,count,cuts",
    [
        ("uniform", 1, ()),
        ("uniform", 3, ()),
        ("uniform", 5, (1, 5, 7, 8, 10)),
        ("block", 7, (4, 7, 8, 10)),
    ],
)
def test_selection_strict_native_parity(
    monkeypatch, native_attention, mode, dtype, layout, method, count, cuts
):
    kwargs = dict(dtype=dtype, layout=layout, method=method, count=count, cuts=cuts)
    expected, off, _ = run_selection_case(monkeypatch, native_attention, "off", **kwargs)
    actual, enabled, owners = run_selection_case(monkeypatch, native_attention, mode, **kwargs)
    assert_exact(actual, expected)
    assert owners and enabled["compressor"] == off["compressor"] and enabled["keys"] == off["keys"]
    if mode == "observe":
        assert enabled["selection"] == off["selection"] and enabled["selection_replay"] > 0
    else:
        assert enabled["selection"] < off["selection"] and enabled["selection_replay"] == 0


@pytest.mark.usefixtures("cpu_checkpoint_rng")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"coefficient": 0.3},
        {"full": False},
        {"max_bytes": 0},
        {"max_bytes": 200, "count": 12},
        {"short": True},
        {"objective": "global_kv", "cuts": (7,)},
        {"objective": "indexer_k", "cuts": (7,)},
    ],
)
@pytest.mark.parametrize("mode", ["observe", "replay"])
def test_selection_fallback_and_side_only(monkeypatch, native_attention, mode, kwargs):
    expected, off, _ = run_selection_case(monkeypatch, native_attention, "off", **kwargs)
    actual, enabled, owners = run_selection_case(monkeypatch, native_attention, mode, **kwargs)
    assert_exact(actual, expected)
    assert enabled["compressor"] == off["compressor"] and enabled["keys"] == off["keys"]
    if kwargs.get("coefficient") or kwargs.get("full") is False or "max_bytes" in kwargs:
        assert enabled["selection"] == off["selection"]
    if "max_bytes" in kwargs:
        assert any(owner.fallback for owner in owners)


def _probe():
    config = _config(coefficient=0.0)
    module = torch.nn.Module()
    module.config = config
    module.indexer = torch.nn.Linear(2, 2)
    module.indexer.use_fused_kernels = module.use_fused_kernels = False
    module.layer_idx = module.kv_source_layer = module.index_source_layer = 2
    module.is_candidate_source = module.uses_candidates = True
    module.compress_ratio = 2
    x = torch.randn(3, 1, 2)
    state = CSA2State(indexer_k=x, kv_source_layer=2, candidate_source_layer=2)
    candidates = CSA2CandidateBlocks(
        torch.tensor([[0, 1]], dtype=torch.int32), torch.tensor([2], dtype=torch.int32), 2
    )
    indices = torch.tensor([[0, 1]], dtype=torch.int64)
    return module, state, x, candidates, indices


@pytest.mark.parametrize(
    "fault",
    [
        "candidates",
        "geometry",
        "source",
        "fusion",
        "candidate_scoring",
        "parameters",
        "missing",
        "schema",
        "layout",
        "layer",
    ],
)
def test_selection_provenance_hard_error_and_cleanup(monkeypatch, fault):
    module, state, x, candidates, indices = _probe()
    owner = runtime.SelectionCheckpoint("replay", 1024)
    forward, replay = owner.contexts()
    compute = lambda: (indices, None, candidates)
    if fault == "layout":
        from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
            build_csa2_thd_layout,
        )

        params, _, valid = _packed([1, 4], [2, 5])
        state.thd_layout = build_csa2_thd_layout(params, valid.numel())
    with forward:
        owner.select(module, state, x, x, candidates, compute)
    if fault == "candidates":
        candidates.indices.add_(1)
    elif fault == "geometry":
        x = x[:1]
    elif fault == "source":
        state.kv_source_layer += 1
    elif fault == "fusion":
        monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    elif fault == "candidate_scoring":
        monkeypatch.setenv(
            "MCORE_CSA2_CANDIDATE_SCORING",
            "0" if runtime.os.getenv("MCORE_CSA2_CANDIDATE_SCORING", "0") == "1" else "1",
        )
    elif fault == "parameters":
        with torch.no_grad():
            module.indexer.weight.add_(1)
    elif fault == "missing":
        owner.entries.clear()
    elif fault == "layout":
        state.thd_layout.valid_tokens.logical_not_()
    elif fault == "layer":
        module = _probe()[0]
    else:
        monkeypatch.setattr(runtime, "_SCHEMA_VERSION", runtime._SCHEMA_VERSION + 1)
    with pytest.raises(RuntimeError, match="provenance|missing"):
        with replay:
            owner.select(module, state, x, x, candidates, compute)
    assert owner.finished and not owner.entries and runtime.selection_checkpoint() is None


@pytest.mark.parametrize("mode", ["observe", "replay"])
def test_selection_clone_exception_nesting_and_repeated_replay(mode):
    module, state, x, candidates, indices = _probe()
    owner = runtime.SelectionCheckpoint(mode, 1024)
    forward, replay = owner.contexts()
    with forward:
        owner.select(module, state, x, x, candidates, lambda: (indices, None, candidates))
        with pytest.raises(RuntimeError, match="Nested"):
            runtime.SelectionCheckpoint(mode, 1024).contexts()[0].__enter__()
    indices.fill_(9)
    candidates.lengths.fill_(1)
    # Cache clones are immutable snapshots, not aliases of returned metadata.
    entry = next(iter(owner.entries.values()))
    assert (
        torch.equal(entry.indices, torch.tensor([[0, 1]])) and entry.candidates.lengths.item() == 2
    )
    with pytest.raises(ValueError, match="probe"):
        with replay:
            raise ValueError("probe")
    assert not owner.entries and runtime.selection_checkpoint() is None
    with pytest.raises(RuntimeError, match="completed"):
        with replay:
            pass


@pytest.mark.usefixtures("cpu_checkpoint_rng")
def test_checkpoint_context_api_explicit_phase_rng_and_repeated_backward():
    owner = runtime.SelectionCheckpoint("replay", 1024)
    phases = []
    x = torch.ones(3, requires_grad=True)

    def function(value):
        phases.append(runtime.selection_checkpoint().phase)
        return value * torch.rand_like(value)

    output = checkpoint_runtime.checkpoint(function, False, x, context_fn=owner.contexts)
    rng = torch.get_rng_state().clone()
    output.sum().backward(retain_graph=True)
    assert phases == ["forward", "replay"] and torch.equal(rng, torch.get_rng_state())
    assert torch.equal(x.grad, output.detach())
    with pytest.raises(RuntimeError, match="completed"):
        output.sum().backward()
    assert runtime.selection_checkpoint() is None and not checkpoint_runtime.is_checkpointing()


@pytest.mark.parametrize(
    "changes",
    [
        {"dsa_indexer_loss_coeff": None},
        {"dsa_indexer_loss_coeff": False},
        {"dsa_indexer_loss_coeff": True},
        {"experimental_attention_variant": None},
        {"experimental_attention_variant": "dsa"},
        {"dsa_indexer_loss_coeff": float("nan")},
        {"dsa_indexer_loss_coeff": float("inf")},
        {"dsa_indexer_loss_coeff": -0.2},
        {"dsa_indexer_loss_coeff": 0.2},
        {"dsa_kernel_backend": "auto"},
        {"dsa_indexer_precision": "mxfp8"},
        {"fp8": "hybrid"},
        {"fp4": "nvfp4"},
        {"quant_recipe": object()},
        {"cuda_graph_impl": "local"},
        {"distribute_saved_activations": True},
        {"fine_grained_activation_offloading": True},
    ],
)
def test_ineligible_configs_keep_original_path(monkeypatch, changes):
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "replay")
    config = SimpleNamespace(**vars(_config(coefficient=0.0)))
    for name, value in changes.items():
        setattr(config, name, value)
    assert runtime.selection_checkpoint_context_fn(config) is None


def test_switch_validation_and_compile_graph_bypass(monkeypatch):
    config = _config(coefficient=0.0)
    monkeypatch.delenv("MCORE_CSA2_RECOMPUTE_SELECTION", raising=False)
    assert runtime.selection_checkpoint_context_fn(config) is None
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "replay")
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION_MAX_BYTES", "-1")
    with pytest.raises(ValueError, match="nonnegative"):
        runtime.selection_checkpoint_context_fn(config)
    monkeypatch.delenv("MCORE_CSA2_RECOMPUTE_SELECTION_MAX_BYTES")
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "typo")
    with pytest.raises(ValueError, match="off, observe, or replay"):
        runtime.selection_checkpoint_context_fn(config)
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "replay")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert runtime.selection_checkpoint_context_fn(config) is None


@pytest.mark.parametrize("phase", ["forward", "replay"])
def test_selection_exception_and_observe_mismatch_cleanup(phase):
    module, state, x, candidates, indices = _probe()
    owner = runtime.SelectionCheckpoint("observe", 1024)
    forward, replay = owner.contexts()
    if phase == "forward":
        with pytest.raises(ValueError, match="probe"):
            with forward:
                owner.select(module, state, x, x, candidates, lambda: (indices, None, candidates))
                raise ValueError("probe")
    else:
        with forward:
            owner.select(module, state, x, x, candidates, lambda: (indices, None, candidates))
        with pytest.raises(RuntimeError, match="differs"):
            with replay:
                owner.select(
                    module, state, x, x, candidates, lambda: (indices + 1, None, candidates)
                )
    assert owner.finished and not owner.entries and runtime.selection_checkpoint() is None


def test_whole_group_budget_fallback_after_partial_cache():
    module, state, x, _, indices = _probe()
    owner = runtime.SelectionCheckpoint("replay", 20)
    forward, replay = owner.contexts()
    calls = []

    def compute():
        calls.append(1)
        return indices, None, None

    with forward:
        owner.select(module, state, x, x, None, compute)
        assert owner.used_bytes == 16
        module.layer_idx += 1
        owner.select(module, state, x, x, None, compute)
        assert owner.fallback and not owner.entries and owner.used_bytes == 0
    with replay:
        owner.select(module, state, x, x, None, compute)
        module.layer_idx -= 1
        owner.select(module, state, x, x, None, compute)
    assert len(calls) == 4 and not owner.entries


@pytest.mark.usefixtures("cpu_checkpoint_rng")
def test_plain_nested_native_checkpoint_is_rejected():
    owner = runtime.SelectionCheckpoint("replay", 1024)
    x = torch.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="Nested native"):
        checkpoint_runtime.checkpoint(
            lambda value: checkpoint_runtime.checkpoint(lambda y: y * 2, False, value),
            False,
            x,
            context_fn=owner.contexts,
        )
    assert owner.finished and not owner.entries and runtime.selection_checkpoint() is None
    assert not checkpoint_runtime.is_checkpointing()


@pytest.mark.usefixtures("cpu_checkpoint_rng")
def test_saved_input_mutation_cleans_cache_before_replay():
    module, state, x, candidates, indices = _probe()
    x.requires_grad_()
    owner = runtime.SelectionCheckpoint("replay", 1024)

    def function(value):
        runtime.selection_checkpoint().select(
            module, state, value, value, candidates, lambda: (indices, None, candidates)
        )
        return value * 2

    output = checkpoint_runtime.checkpoint(function, False, x, context_fn=owner.contexts)
    assert owner.entries
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        output.sum().backward()
    assert owner.finished and not owner.entries and runtime.selection_checkpoint() is None
    assert not checkpoint_runtime.is_checkpointing()


@pytest.mark.parametrize("graph_phase", ["is_graph_warmup", "is_graph_capturing"])
def test_graph_execution_never_enters_selection_context(monkeypatch, graph_phase):
    from megatron.core.transformer import cuda_graphs

    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "replay")
    monkeypatch.setattr(cuda_graphs, graph_phase, lambda: True)
    assert runtime.selection_checkpoint_context_fn(_config(coefficient=0.0)) is None
    owner = runtime.SelectionCheckpoint("replay", 1024)
    x = torch.ones(3, requires_grad=True)
    output = checkpoint_runtime.checkpoint(lambda y: y * 2, False, x, context_fn=owner.contexts)
    output.sum().backward()
    assert not owner.forward_done and torch.equal(x.grad, torch.full_like(x, 2))


@pytest.mark.usefixtures("cpu_checkpoint_rng")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_pointwise_fusion_remains_cache_eligible(monkeypatch, native_attention, dtype):
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    expected, off, _ = run_selection_case(monkeypatch, native_attention, "off", dtype=dtype)
    actual, enabled, owners = run_selection_case(
        monkeypatch, native_attention, "replay", dtype=dtype
    )
    assert_exact(actual, expected)
    assert owners and enabled["selection"] < off["selection"]


@pytest.mark.usefixtures("cpu_checkpoint_rng")
@pytest.mark.parametrize("mode", ["off", "observe", "replay"])
@pytest.mark.parametrize("layout", ["sbhd", "thd"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("coefficient", [0.0, 0.3])
def test_candidate_scoring_keeps_real_wrapper_and_all_gradients(
    monkeypatch, native_attention, mode, layout, dtype, coefficient
):
    kwargs = dict(dtype=dtype, layout=layout, coefficient=coefficient)
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
    expected, _, _ = run_selection_case(monkeypatch, native_attention, mode, **kwargs)
    successful = []
    original = indexer_runtime.candidate_projected_scores

    def candidate_scores(*args, **kw):
        assert args[6] == 1, "Ratio-2 selection must never enter candidate scoring"
        result = original(*args, **kw)
        if result is not None and result.numel():
            successful.append(result.shape)
        return result

    monkeypatch.setattr(indexer_runtime, "candidate_projected_scores", candidate_scores)
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    actual, _, _ = run_selection_case(monkeypatch, native_attention, mode, **kwargs)
    assert_exact(actual, expected)
    if coefficient == 0.0 and dtype == torch.bfloat16:
        assert successful, "Expected actual native BF16 candidate scoring, not a dense fallback"
    if dtype == torch.float32:
        assert not successful


def _probe_layouts(state):
    from megatron.core.transformer.experimental_attention_variant.csa_utils.thd_utils import (
        build_csa2_thd_layout,
    )

    params, _, valid = _packed([1, 4], [2, 5], tail=3)
    state.thd_layout = build_csa2_thd_layout(params, valid.numel())
    state.compressed_layout = state.thd_layout.for_compression(2)
    # Both original and replacement can have version zero, with different values.
    for name in ("thd_layout", "compressed_layout"):
        layout = getattr(state, name)
        values = {
            field.name: torch.tensor(value.tolist(), dtype=value.dtype)
            for field in fields(layout)
            if isinstance(value := getattr(layout, field.name), torch.Tensor)
        }
        setattr(state, name, replace(layout, **values))


_LAYOUT_FIELDS = [
    ("thd_layout", name)
    for name in ("cu_seqlens", "cu_seqlens_padded", "position_ids", "sequence_ids", "valid_tokens")
] + [
    ("compressed_layout", name)
    for name in (
        "cu_seqlens",
        "cu_seqlens_padded",
        "position_ids",
        "sequence_ids",
        "source_indices",
        "valid_groups",
    )
]


@pytest.mark.parametrize("mode", ["observe", "replay"])
@pytest.mark.parametrize("layout_name,field_name", _LAYOUT_FIELDS)
@pytest.mark.parametrize("changed", [False, True])
def test_layout_replacement_is_exact_not_version_or_identity(
    mode, layout_name, field_name, changed
):
    module, state, x, _, indices = _probe()
    _probe_layouts(state)
    layout = getattr(state, layout_name)
    value = getattr(layout, field_name)
    assert value._version == 0
    if not changed:
        # Same-valued recreation must pass even with a different version counter.
        value.copy_(value)
    owner = runtime.SelectionCheckpoint(mode, 4096)
    forward, replay = owner.contexts()
    calls = []

    def compute():
        calls.append(1)
        return indices, None, None

    with forward:
        owner.select(module, state, x, x, None, compute)
    values = value.flatten().tolist()
    if changed:
        values[0] = not values[0] if value.dtype == torch.bool else values[0] + 1
    replacement = torch.tensor(values, dtype=value.dtype).reshape(value.shape)
    assert replacement._version == 0 and runtime._geometry(replacement) == runtime._geometry(value)
    setattr(state, layout_name, replace(layout, **{field_name: replacement}))
    if changed:
        with pytest.raises(RuntimeError, match="layout metadata mismatch"):
            with replay:
                owner.select(module, state, x, x, None, compute)
        assert len(calls) == 1
    else:
        with replay:
            result = owner.select(module, state, x, x, None, compute)
        assert torch.equal(result[0], indices)
        assert len(calls) == (2 if mode == "observe" else 1)
    assert owner.finished and not owner.entries and not owner.layout_snapshots
    assert owner.used_bytes == 0 and runtime.selection_checkpoint() is None


@pytest.mark.parametrize("budget_fallback", [False, True])
def test_layout_snapshots_are_integer_only_budgeted_and_group_deduplicated(
    monkeypatch, budget_fallback
):
    module, state, x, _, indices = _probe()
    _probe_layouts(state)
    layout_bytes = sum(
        value.numel() * value.element_size() for _, value in runtime._layout_tensors(state)
    )
    index_bytes = indices.numel() * indices.element_size()
    owner = runtime.SelectionCheckpoint(
        "replay", index_bytes + layout_bytes - 1 if budget_fallback else 4096
    )
    forward, replay = owner.contexts()
    cloned = []
    original = torch.Tensor.clone

    def clone(tensor, *args, **kwargs):
        cloned.append(tensor.dtype)
        assert tensor.dtype in runtime._METADATA_DTYPES
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", clone)
    with forward:
        owner.select(module, state, x, x, None, lambda: (indices, None, None))
        if budget_fallback:
            assert owner.fallback and not owner.layout_snapshots and not cloned
            assert not owner.entries and owner.used_bytes == 0
        else:
            assert owner.used_bytes == index_bytes + layout_bytes
            first = owner.entries[(module, module.layer_idx)].layout_snapshot
            assert len(cloned) == len(first) + 1
            _probe_layouts(state)  # independently rebuilt, equal-valued metadata
            cloned.clear()  # count only selection-owner clones, not layout construction
            module.layer_idx += 1
            owner.select(module, state, x, x, None, lambda: (indices, None, None))
            second = owner.entries[(module, module.layer_idx)].layout_snapshot
            assert all(a[1] is b[1] for a, b in zip(first, second))
            assert owner.used_bytes == 2 * index_bytes + layout_bytes
            assert len(cloned) == 1
    with replay:
        if not budget_fallback:
            module.layer_idx -= 1
            owner.select(module, state, x, x, None, lambda: pytest.fail("selection recomputed"))
            module.layer_idx += 1
            owner.select(module, state, x, x, None, lambda: pytest.fail("selection recomputed"))
        else:
            owner.select(module, state, x, x, None, lambda: (indices, None, None))
    assert not owner.layout_snapshots and owner.used_bytes == 0


@pytest.mark.parametrize("layout_name", ["thd_layout", "compressed_layout"])
def test_float_layout_is_rejected_without_cloning(layout_name):
    module, state, x, _, indices = _probe()
    _probe_layouts(state)
    layout = getattr(state, layout_name)
    setattr(state, layout_name, replace(layout, position_ids=layout.position_ids.float()))
    owner = runtime.SelectionCheckpoint("replay", 4096)
    with pytest.raises(RuntimeError, match="integer/boolean layout"):
        with owner.contexts()[0]:
            owner.select(module, state, x, x, None, lambda: (indices, None, None))
    assert owner.finished and not owner.entries and not owner.layout_snapshots


@pytest.mark.parametrize(
    "fault",
    [
        "topk",
        "n_heads",
        "head_dim",
        "precision",
        "cp_partition_mode",
        "global_kv",
        "global_kv_flat",
        "indexer_parameter_replace",
        "indexer_buffer",
        "compressor_parameter",
        "compressor_buffer",
        "compressor_parameter_replace",
        "compressor_buffer_replace",
        "rotary_parameter",
        "rotary_buffer",
        "rotary_parameter_replace",
        "rotary_buffer_replace",
        "rotary_plain_tensor",
        "rotary_scalar",
    ],
)
def test_extended_selection_provenance_hard_error_and_cleanup(fault):
    module, state, x, _, indices = _probe()
    for name, value in (("topk", 2), ("n_heads", 1), ("head_dim", 2), ("precision", "bf16")):
        setattr(module.indexer, name, value)
    module.config.cp_partition_mode = "contiguous"
    module.indexer.register_buffer("metadata", torch.ones(2))
    module.compressor = torch.nn.Linear(2, 2)
    module.compressor.register_buffer("metadata", torch.ones(2))
    module.rotary_pos_emb = torch.nn.Linear(2, 2)
    module.rotary_pos_emb.register_buffer("metadata", torch.ones(2))
    module.rotary_pos_emb.inv_freq = torch.ones(2)
    module.rotary_pos_emb.scaling_factor = 1.0
    state.global_kv = x
    state.global_kv_flat = x.reshape(-1, 2)
    owner = runtime.SelectionCheckpoint("replay", 4096)
    forward, replay = owner.contexts()
    with forward:
        owner.select(module, state, x, x, None, lambda: (indices, None, None))
    with torch.no_grad():
        if fault in ("topk", "n_heads", "head_dim"):
            setattr(module.indexer, fault, getattr(module.indexer, fault) + 1)
        elif fault == "precision":
            module.indexer.precision = "mxfp8"
        elif fault == "cp_partition_mode":
            module.config.cp_partition_mode = "zigzag"
        elif fault in ("global_kv", "global_kv_flat"):
            setattr(state, fault, getattr(state, fault)[:1])
        elif fault == "rotary_plain_tensor":
            module.rotary_pos_emb.inv_freq = torch.zeros(2)
        elif fault == "rotary_scalar":
            module.rotary_pos_emb.scaling_factor = 2.0
        else:
            target = (
                module.rotary_pos_emb
                if fault.startswith("rotary")
                else (module.compressor if fault.startswith("compressor") else module.indexer)
            )
            name = "weight" if "parameter" in fault else "metadata"
            tensor = getattr(target, name)
            if fault.endswith("replace"):
                replacement = torch.zeros_like(tensor)
                setattr(
                    target,
                    name,
                    torch.nn.Parameter(replacement) if name == "weight" else replacement,
                )
            else:
                tensor.add_(1)
    with pytest.raises(RuntimeError, match="provenance"):
        with replay:
            owner.select(
                module, state, x, x, None, lambda: pytest.fail("stale selection recomputed")
            )
    assert owner.finished and not owner.entries and not owner.layout_snapshots
    assert runtime.selection_checkpoint() is None


@pytest.mark.usefixtures("cpu_checkpoint_rng")
@pytest.mark.parametrize("fault", ["parameter", "buffer", "parameter_replace", "buffer_replace"])
def test_full_checkpoint_guards_upstream_qr_projection_group(monkeypatch, native_attention, fault):
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", "replay")
    config = _full_config(_config(coefficient=0.0), "uniform", 12)
    stack = _stack(config, attention=native_attention)
    qr = stack.layers[0].inner_layer.self_attention.linear_q_down_proj
    qr.register_buffer("metadata", torch.ones(2))
    owners = []
    contexts = runtime.SelectionCheckpoint.contexts

    def capture(owner):
        owners.append(owner)
        return contexts(owner)

    monkeypatch.setattr(runtime.SelectionCheckpoint, "contexts", capture)
    x = torch.randn(9, 2, config.hidden_size, requires_grad=True)
    output = stack(x, attention_mask=None)
    assert len(owners) == 1 and owners[0].group_versions and owners[0].entries
    with torch.no_grad():
        name = "weight" if fault.startswith("parameter") else "metadata"
        if fault.endswith("replace"):
            value = torch.zeros_like(getattr(qr, name))
            setattr(qr, name, torch.nn.Parameter(value) if name == "weight" else value)
        else:
            getattr(qr, name).add_(1)
    with pytest.raises(RuntimeError, match="checkpoint group parameter/buffer provenance"):
        output.sum().backward()
    assert owners[0].finished and not owners[0].entries and not owners[0].layout_snapshots
    assert runtime.selection_checkpoint() is None and not checkpoint_runtime.is_checkpointing()
    assert x.grad is None


@pytest.mark.parametrize("mode", ["off", "replay"])
def test_disabled_factory_does_not_traverse_layers(monkeypatch, mode):
    monkeypatch.setenv("MCORE_CSA2_RECOMPUTE_SELECTION", mode)
    config = _config(coefficient=0.0)
    if mode == "replay":
        config.distribute_saved_activations = True

    def layers():
        pytest.fail("disabled selection factory traversed checkpoint layers")
        yield

    assert runtime.selection_checkpoint_context_fn(config, group_layers=layers()) is None
