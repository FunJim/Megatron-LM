# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Indexer-only dispatch and native numerical contracts, independent of process groups."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.fusions import fused_csa2_indexer as scoring
from megatron.core.fusions.fused_csa2_indexer import (
    candidate_scoring_enabled,
    indexer_fusion_enabled,
    indexer_sort_rows,
    relu_weight_sum,
)
from megatron.core.transformer.experimental_attention_variant import csa2 as runtime
from megatron.core.transformer.experimental_attention_variant.csa2 import CSA2Indexer
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_checkpoint import (
    checkpoint_selection_scope,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_native_chunking import (
    _FrequencyTable,
    _indexer,
    _layout,
)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_native_pointwise_dispatch_is_exact(monkeypatch, dtype):
    monkeypatch.setenv('MCORE_CSA2_INDEXER_FUSION', '1')
    torch.manual_seed(41)
    values = torch.randn(17, 3, 19, dtype=dtype)
    weights = torch.randn(17, 3, dtype=torch.float32)
    original_weights = weights.clone()
    with torch.no_grad():
        expected = (values.relu() * weights.unsqueeze(-1)).sum(1)
        actual = relu_weight_sum(values.clone(), weights, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(weights, original_weights, rtol=0, atol=0)
    assert actual.dtype == torch.float32


def test_supervision_keeps_eager_inputs_and_gradients(monkeypatch):
    monkeypatch.setenv('MCORE_CSA2_INDEXER_FUSION', '1')
    values = torch.randn(17, 3, 19, requires_grad=True)
    weights = torch.randn(17, 3, requires_grad=True)
    original = values.detach().clone()
    reference = (values.relu() * weights.unsqueeze(-1)).sum(1)
    actual = relu_weight_sum(values, weights, 1)
    ref_grads = torch.autograd.grad(reference.square().mean(), (values, weights))
    got_grads = torch.autograd.grad(actual.square().mean(), (values, weights))
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(values, original, rtol=0, atol=0)
    for got, expected in zip(got_grads, ref_grads):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    with torch.no_grad():
        relu_weight_sum(values, weights, 1)
    torch.testing.assert_close(values, original, rtol=0, atol=0)


def test_indexer_sort_override_preserves_config_and_ties(monkeypatch):
    monkeypatch.setenv('MCORE_CSA2_INDEXER_SORT_ROWS', '11')
    model = SimpleNamespace(config=SimpleNamespace(csa_query_chunk_size=7), topk=5)
    scores = torch.randint(-2, 3, (101, 33)).float().T
    scores[0] = 0
    scores[1] = -torch.inf
    before = scores.clone()
    actual = CSA2Indexer.select_indices(model, scores)
    ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :5].sort(dim=-1).values
    expected = ids.masked_fill(~scores.gather(-1, ids).isfinite(), -1).int()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(scores, before, rtol=0, atol=0)
    assert model.config.csa_query_chunk_size == 7
    assert torch.equal(actual[0], torch.arange(5, dtype=torch.int32))
    assert torch.equal(actual[1], torch.full((5,), -1, dtype=torch.int32))


def test_execution_switch_validation(monkeypatch):
    monkeypatch.delenv('MCORE_CSA2_INDEXER_FUSION', raising=False)
    monkeypatch.delenv('MCORE_CSA2_INDEXER_SORT_ROWS', raising=False)
    assert not indexer_fusion_enabled()
    assert indexer_sort_rows(7) == 7
    monkeypatch.setenv('MCORE_CSA2_INDEXER_FUSION', 'true')
    with pytest.raises(ValueError):
        indexer_fusion_enabled()
    for invalid in ('0', '-1', '2.5', '1; false'):
        monkeypatch.setenv('MCORE_CSA2_INDEXER_SORT_ROWS', invalid)
        with pytest.raises(ValueError):
            indexer_sort_rows(7)


def _candidate_case(kind="thd", ratio=1, dtype=torch.bfloat16, chunk=7):
    torch.manual_seed(42)
    model = _indexer(ratio).to(dtype)
    model.config.csa_query_chunk_size = chunk
    if kind == "sbhd":
        layout, compressed = None, None
        shape, keys, candidate_shape = (43, 2), 43 // ratio, (2, 43)
    else:
        layout = _layout([17, 16, 0, 3], [20, 20, 0, 4], tail=4)
        compressed = layout.for_compression(ratio)
        shape, keys, candidate_shape = (
            (layout.total_tokens, 1),
            compressed.capacity,
            (layout.total_tokens,),
        )
    ids = torch.full((*candidate_shape, 3), -1, dtype=torch.int32)
    flat_ids = ids.reshape(-1, 3)
    flat_ids[:, :2] = torch.tensor([0, 2], dtype=torch.int32)
    flat_ids[::3, 1] = 1
    flat_ids[::5] = -1
    candidates = CSA2CandidateBlocks(ids, (ids >= 0).sum(-1).int(), 2)
    x = torch.randn(*shape, 6, dtype=dtype)
    qr = torch.randn(*shape, 4, dtype=dtype)
    qr[::4] = 0
    latent = torch.randn(keys, 1 if layout else 2, 8, dtype=dtype)
    return (
        model,
        (x, qr, latent, _FrequencyTable()),
        dict(candidates=candidates, thd_layout=layout, compressed_layout=compressed),
    )


@pytest.mark.parametrize("kind", ["thd", "sbhd"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("chunk", [0, 7])
@pytest.mark.parametrize("topk", [0, 5, 100])
@pytest.mark.parametrize("fusion", ["0", "1"])
def test_candidate_only_scores_selection_and_exports_match_native(
    monkeypatch, kind, ratio, dtype, chunk, topk, fusion
):
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", fusion)
    monkeypatch.delenv("MCORE_CSA2_INDEXER_SORT_ROWS", raising=False)
    model, args, kwargs = _candidate_case(kind, ratio, dtype, chunk)
    model.topk = topk
    snapshots = [t.clone() for t in args[:3]]
    scores = []
    original_score = model._score_projected

    def record(*args, **kwargs):
        result = original_score(*args, **kwargs)
        scores.append(result.clone())
        return result

    with torch.no_grad(), patch.object(model, "_score_projected", record):
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs, return_candidates=True)
        expected_scores, scores = scores, []
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        with patch.object(
            runtime, "candidate_projected_scores", wraps=scoring.candidate_projected_scores
        ) as helper:
            actual = model.forward_with_scores(*args, **kwargs, return_candidates=True)
    assert helper.called == (ratio == 1)
    assert len(scores) == len(expected_scores)
    for actual_score, expected_score in zip(scores, expected_scores):
        assert torch.equal(actual_score, expected_score)
    assert torch.equal(actual[0], expected[0])
    assert actual[1] is expected[1] is None
    assert torch.equal(actual[2].indices, expected[2].indices)
    assert torch.equal(actual[2].lengths, expected[2].lengths)
    for snapshot, value in zip(snapshots, args[:3]):
        assert torch.equal(snapshot, value)


@pytest.mark.parametrize("setting", ["0", "1"])
@pytest.mark.parametrize("replay_first", [False, True])
def test_candidate_scoring_reuses_native_selection_across_checkpoint_microbatches(
    monkeypatch, setting, replay_first
):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", setting)
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    model, args, kwargs = _candidate_case()
    inputs = [args[0].clone().requires_grad_(), (args[0] + 1).requires_grad_()]
    published = []

    def group(x):
        with torch.no_grad():
            indices, _, blocks = model.forward_with_scores(
                x, *args[1:], **kwargs, return_candidates=True
            )
        published.append((indices, blocks.indices, blocks.lengths))
        return (x * indices[:, :1].reshape(-1, 1, 1).float()).sum()

    with patch.object(model, "_score_projected", wraps=model._score_projected) as score:
        outputs = [
            checkpoint(checkpoint_selection_scope(group), x, use_reentrant=True) for x in inputs
        ]
        forward_calls = score.call_count
        for i in ([1, 0] if replay_first else [0, 1]):
            outputs[i].backward()
        assert score.call_count == forward_calls
    replayed = published[2:]
    for i, cached in enumerate(published[:2]):
        actual = replayed[1 - i] if replay_first else replayed[i]
        assert all(x is y for x, y in zip(cached, actual))
        expected_grad = cached[0][:, :1].reshape(-1, 1, 1).float().expand_as(inputs[i])
        assert torch.equal(inputs[i].grad, expected_grad)


@pytest.mark.parametrize("supervision_request", ["return_scores", "return_loss_inputs"])
def test_candidate_supervision_requests_preserve_dense_path(monkeypatch, supervision_request):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    model, args, kwargs = _candidate_case()
    with torch.no_grad(), patch.object(runtime, "candidate_projected_scores") as helper:
        result = model.forward_with_scores(*args, **kwargs, **{supervision_request: True})
    assert not helper.called
    assert result[1] is not None


@pytest.mark.parametrize("kind", ["thd", "sbhd"])
def test_candidate_scoring_never_replaces_graph_connected_supervision(monkeypatch, kind):
    model, args, kwargs = _candidate_case(kind)
    grads = []
    for setting in ("0", "1"):
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", setting)
        model.zero_grad(set_to_none=True)
        inputs = [x.detach().clone().requires_grad_() for x in args[:3]]
        with patch.object(runtime, "candidate_projected_scores") as helper:
            _, scores, _ = model.forward_with_scores(*inputs, args[3], **kwargs, return_scores=True)
            scores.masked_fill(~scores.isfinite(), 0).square().mean().backward()
        assert not helper.called
        grads.append(
            ([x.grad.clone() for x in inputs], [p.grad.clone() for p in model.parameters()])
        )
    for expected, actual in zip(grads[0], grads[1]):
        assert all(torch.equal(x, y) for x, y in zip(expected, actual))


@pytest.mark.parametrize("invalid", ["", "true", "2", "-1"])
def test_candidate_switch_rejects_invalid_values_before_projection(monkeypatch, invalid):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", invalid)
    model, args, kwargs = _candidate_case()
    with (
        patch.object(model, "_project_inputs") as project,
        pytest.raises(ValueError, match="must be 0 or 1"),
    ):
        model.forward_with_scores(*args, **kwargs)
    assert not project.called


def test_candidate_switch_defaults_off(monkeypatch):
    monkeypatch.delenv("MCORE_CSA2_CANDIDATE_SCORING", raising=False)
    assert not candidate_scoring_enabled()


@pytest.mark.parametrize("fault", ["lengths", "duplicate", "order", "range", "negative", "padding"])
def test_candidate_metadata_rejects_invalid_values(monkeypatch, fault):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    model, args, kwargs = _candidate_case()
    candidates = kwargs["candidates"]
    ids = candidates.indices.clone()
    lengths = candidates.lengths.clone()
    if fault == "lengths":
        lengths[1] = 0
    else:
        ids[1] = torch.tensor(
            {
                "duplicate": [0, 0, -1],
                "order": [2, 0, -1],
                "range": [0, 99, -1],
                "negative": [0, -2, -1],
                "padding": [0, -1, 2],
            }[fault],
            dtype=torch.int32,
        )
    kwargs["candidates"] = replace(candidates, indices=ids, lengths=lengths)
    with torch.no_grad(), pytest.raises(ValueError):
        model.forward_with_scores(*args, **kwargs)


@pytest.mark.parametrize("input_index", [0, 1, 2])
def test_candidate_helper_rejects_unproven_fp32_storage(input_index):
    model, args, kwargs = _candidate_case()
    projected = list(
        model._project_inputs(
            *args, thd_layout=kwargs["thd_layout"], compressed_layout=kwargs["compressed_layout"]
        )
    )
    projected[input_index] = projected[input_index].float()
    c = kwargs["candidates"]
    with torch.no_grad():
        assert (
            scoring.candidate_projected_scores(
                *projected,
                c.indices,
                c.lengths,
                c.block_size,
                1,
                7,
                thd_layout=kwargs["thd_layout"],
                compressed_layout=kwargs["compressed_layout"],
            )
            is None
        )


def test_candidate_resource_budget_falls_back_before_scoring(monkeypatch):
    model, args, kwargs = _candidate_case()
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
    with torch.no_grad():
        expected = model.forward_with_scores(*args, **kwargs)
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    monkeypatch.setattr(scoring, "_CANDIDATE_SCORING_MAX_BYTES", 1)
    with (
        torch.no_grad(),
        patch.object(torch, "bmm", side_effect=AssertionError("candidate gather must not run")),
    ):
        actual = model.forward_with_scores(*args, **kwargs)
    assert torch.equal(actual[0], expected[0])


@pytest.mark.parametrize("kernel", ["_candidate_dot", "_candidate_scatter"])
def test_candidate_dynamic_metadata_does_not_specialize_packing(kernel):
    if scoring.triton is None:
        pytest.skip("Triton not installed")
    fn = getattr(scoring, kernel)
    dynamic = {
        "ROW_START",
        "QUERY_COUNT",
        "C",
        "LOCAL_WIDTH",
        "KEY_COUNT",
        "NUM_SEQUENCES",
        "ID_STRIDE_ROW",
        "ID_STRIDE_COL",
        "META_STRIDE_PREFIX",
    }
    metadata = {
        "query_sequences",
        "query_positions",
        "query_valid",
        "prefixes",
        "key_sequences",
        "key_positions",
        "key_valid",
    }
    parameters = {p.name: p for p in fn.params}
    assert all(parameters[name].do_not_specialize for name in dynamic)
    assert all(parameters[name].do_not_specialize_on_alignment for name in metadata)
    assert parameters["BLOCK_SIZE"].is_constexpr


@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_candidate_streaming_preserves_dynamic_packing_and_global_cp_columns(
    monkeypatch, cp_size, cp_rank
):
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    model = _indexer(1)
    model.config.csa_query_chunk_size = 7
    for real, padded, tail in (([17, 16, 0, 3], [20, 20, 0, 4], 4), ([29, 5, 18], [32, 8, 20], 4)):
        full = _layout(real, padded, tail)
        local_tokens = full.total_tokens // cp_size
        start, end = cp_rank * local_tokens, (cp_rank + 1) * local_tokens
        layout = replace(
            full,
            total_tokens=local_tokens,
            cp_size=cp_size,
            cp_rank=cp_rank,
            sequence_ids=full.sequence_ids[start:end],
            position_ids=full.position_ids[start:end],
            valid_tokens=full.valid_tokens[start:end],
        )
        compressed = layout.for_compression(1)
        q = torch.randn(local_tokens, 2, 6, dtype=torch.bfloat16)
        k = torch.randn(compressed.capacity, 6, dtype=torch.bfloat16)
        w = torch.randn(local_tokens, 2, dtype=torch.bfloat16)
        ids = torch.tensor([0, 2, -1], dtype=torch.int32).expand(local_tokens, 3).clone()
        ids[::5] = -1
        c = CSA2CandidateBlocks(ids, (ids >= 0).sum(-1).int(), 2)
        kwargs = dict(
            candidates=c, thd_layout=layout, compressed_layout=compressed, return_candidates=True
        )
        scores = []
        original = model._score_projected

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            scores.append(result.clone())
            return result

        with torch.no_grad(), patch.object(model, "_score_projected", record):
            expected = model._select_projected_chunks(q, k, w, **kwargs, candidate_scoring=False)
            expected_scores, scores = scores, []
            actual = model._select_projected_chunks(q, k, w, **kwargs, candidate_scoring=True)
        assert len(scores) == len(expected_scores)
        assert all(torch.equal(x, y) for x, y in zip(scores, expected_scores))
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1].indices, expected[1].indices)
        assert torch.equal(actual[1].lengths, expected[1].lengths)


def test_candidate_thd_metadata_shape_is_checked_before_addressing():
    model, args, kwargs = _candidate_case()
    layout, compressed, c = kwargs["thd_layout"], kwargs["compressed_layout"], kwargs["candidates"]
    with torch.no_grad():
        q, k, w = model._project_inputs(*args, thd_layout=layout, compressed_layout=compressed)
        with pytest.raises(ValueError, match="incompatible THD metadata"):
            scoring.candidate_projected_scores(
                q,
                k,
                w,
                c.indices,
                c.lengths,
                2,
                1,
                7,
                thd_layout=layout,
                compressed_layout=replace(compressed, valid_groups=compressed.valid_groups[:1]),
            )


def test_candidate_cpu_dot_workspace_remains_query_and_candidate_bounded(monkeypatch):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    model, args, kwargs = _candidate_case()
    with torch.no_grad(), patch.object(torch, "bmm", wraps=torch.bmm) as dot:
        model.forward_with_scores(*args, **kwargs)
    assert dot.called
    for call in dot.call_args_list:
        q, k = call.args
        assert q.shape[0] <= 7
        assert (
            k.shape[-1] == kwargs["candidates"].indices.shape[-1] * kwargs["candidates"].block_size
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="strict IEEE FP32 candidate acceptance requires CUDA"
)
@pytest.mark.parametrize("heads,dim", [(2, 6), (32, 128), (64, 128)])
def test_candidate_cuda_projected_scores_and_complete_indices_are_exact(monkeypatch, heads, dim):
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    torch.manual_seed(42)
    model = _indexer(1)
    model.head_dim, model.n_heads = dim, heads
    model.config.csa_query_chunk_size = 7
    q = torch.randn(43, 1, heads, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(43, 1, dim, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(43, 1, heads, dtype=torch.bfloat16, device="cuda")
    ids = torch.tensor([0, 2, -1], dtype=torch.int32, device="cuda").expand(1, 43, 3).clone()
    ids[:, ::5] = -1
    c = CSA2CandidateBlocks(ids, (ids >= 0).sum(-1).int(), 2)
    with torch.no_grad():
        expected = model._score_projected(q, k, weights, candidates=c)
        actual = scoring.candidate_projected_scores(q, k, weights, c.indices, c.lengths, 2, 1, 7)
        assert actual is not None, "candidate scoring silently fell back"
        torch.cuda.synchronize()
    assert torch.equal(actual, expected), "IEEE FP32 candidate scores must be exact"
    assert torch.equal(model.select_indices(actual), model.select_indices(expected))


@pytest.mark.parametrize(
    'var,switch',
    [
        ('MCORE_CSA2_FULL_CAUSAL_PREFIX', scoring.full_causal_prefix_enabled),
        ('MCORE_CSA2_STABLE_TOPK', scoring.stable_topk_enabled),
        ('MCORE_CSA2_SPARSE_KV_ACCUM', scoring.sparse_kv_accum_enabled),
    ],
)
def test_native_train_switches_are_opt_in_and_strict(monkeypatch, var, switch):
    monkeypatch.delenv(var, raising=False)
    assert not switch()
    monkeypatch.setenv(var, '1')
    assert switch()
    monkeypatch.setenv(var, 'true')
    with pytest.raises(ValueError, match=var):
        switch()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('columns', [513, 8192, 65536, 130976])
def test_stable_topk_exact_ties_and_nan_fallback(monkeypatch, columns):
    torch.manual_seed(507)
    model = SimpleNamespace(config=SimpleNamespace(csa_query_chunk_size=3), topk=512)
    scores = torch.randint(-2, 3, (7, columns), device='cuda').float()
    scores[0] = 0
    scores[0, ::2] = -0.0
    scores[1] = -torch.inf
    scores[2, ::19] = torch.inf
    scores[3, ::7] = torch.tensor([1], dtype=torch.int32, device='cuda').view(torch.float32)[0]
    with torch.no_grad():
        fast = scoring.maybe_stable_topk(scores, model.topk)
        assert (fast is not None) == (columns >= 8192)
        monkeypatch.setenv('MCORE_CSA2_STABLE_TOPK', '0')
        expected = CSA2Indexer.select_indices(model, scores)
        monkeypatch.setenv('MCORE_CSA2_STABLE_TOPK', '1')
        assert torch.equal(CSA2Indexer.select_indices(model, scores), expected)
        assert torch.equal(expected[0], torch.arange(512, device='cuda', dtype=torch.int32))
        bits = torch.tensor([0x7FC00123, -4194013, 0x7F800001], device='cuda', dtype=torch.int32)
        scores[3, :3] = bits.view(torch.float32)
        assert scoring.maybe_stable_topk(scores, model.topk) is None
        expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :512].sort(-1).values
        expected = expected.masked_fill(~scores.gather(-1, expected).isfinite(), -1).int()
        assert torch.equal(CSA2Indexer.select_indices(model, scores), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('ratio', [1, 2])
def test_full_causal_prefix_keeps_scores_and_candidate_blocks_exact(monkeypatch, ratio):
    torch.manual_seed(211)
    model = _indexer(ratio)
    model.n_heads, model.head_dim, model.topk = 32, 128, 512
    model.config.csa_query_chunk_size = 16
    layout = _layout([1021, 0, 19897], [1027, 0, 19997], tail=32)
    layout = replace(
        layout,
        **{
            name: getattr(layout, name).cuda()
            for name in (
                'sequence_ids',
                'position_ids',
                'valid_tokens',
                'cu_seqlens',
                'cu_seqlens_padded',
            )
        },
    )
    compressed = layout.for_compression(ratio)
    # Represent CP partition geometry without introducing another process group.
    layout = replace(
        layout,
        total_tokens=32,
        cp_size=layout.total_tokens // 32,
        sequence_ids=layout.sequence_ids[:32],
        position_ids=layout.position_ids[:32],
        valid_tokens=layout.valid_tokens[:32],
    )
    assert layout.global_total_tokens == compressed.total_tokens
    q = torch.randn(32, 32, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(compressed.capacity, 128, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(32, 32, device='cuda', dtype=torch.bfloat16)
    monkeypatch.setenv('MCORE_CSA2_INDEXER_FUSION', '1')
    prior = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    kwargs = dict(
        candidates=None, thd_layout=layout, compressed_layout=compressed, return_candidates=True
    )
    try:
        monkeypatch.setenv('MCORE_CSA2_FULL_CAUSAL_PREFIX', '0')
        expected, expected_blocks = model._select_projected_chunks(q, k, w, **kwargs)
        monkeypatch.setenv('MCORE_CSA2_FULL_CAUSAL_PREFIX', '1')
        with patch.object(torch, 'einsum', wraps=torch.einsum) as dot:
            actual, actual_blocks = model._select_projected_chunks(q, k, w, **kwargs)
        assert len(dot.call_args_list) == 2
        assert all(call.args[2].shape[0] < k.shape[0] for call in dot.call_args_list)
        assert torch.equal(actual, expected)
        assert torch.equal(actual_blocks.indices, expected_blocks.indices)
        assert torch.equal(actual_blocks.lengths, expected_blocks.lengths)
        with torch.no_grad():
            kwargs.pop('return_candidates')
            full = model._score_projected(q, k, w, **kwargs)
            cropped = model._score_projected(q, k, w, causal_query_end=32, **kwargs)
            assert torch.equal(full, cropped)
        model.owns_k = False
        with patch.object(torch, 'einsum', wraps=torch.einsum) as dot:
            model._select_projected_chunks(q, k, w, **kwargs, return_candidates=False)
        assert all(call.args[2].shape[0] == k.shape[0] for call in dot.call_args_list)
    finally:
        torch.set_float32_matmul_precision(prior)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize(
    'deterministic,kv_dtype,capacity,enabled',
    [
        (False, torch.float32, 65536, True),
        (True, torch.float32, 65536, False),
        (False, torch.bfloat16, 65536, True),
        (False, torch.float32, 1024, False),
    ],
)
def test_csa2_sparse_kv_accum_dispatch_and_grads(
    monkeypatch, deterministic, kv_dtype, capacity, enabled
):
    from megatron.core.transformer.experimental_attention_variant import csa

    torch.manual_seed(938)
    q = torch.randn(35, 4, 64, device='cuda', dtype=torch.bfloat16)
    kv = torch.randn(capacity, 64, device='cuda', dtype=kv_dtype)
    sink = torch.randn(4, device='cuda')
    idx = torch.randint(capacity, (35, 24), dtype=torch.int32, device='cuda')
    idx[0] = -1
    idx[:, 1:9] = 16
    scale = 64**-0.5
    model = SimpleNamespace(
        compress_ratio=0,
        attn_sink=sink,
        softmax_scale=scale,
        config=SimpleNamespace(csa_query_chunk_size=16),
    )

    def run(on):
        monkeypatch.setenv('MCORE_CSA2_SPARSE_KV_ACCUM', str(int(on)))
        a, b, s = [x.detach().requires_grad_() for x in (q, kv, sink)]
        model.attn_sink = s
        with patch.object(
            csa, '_gathered_sparse_attention', wraps=csa._gathered_sparse_attention
        ) as core:
            y, _ = runtime.CompressedSparseAttention2._forward_unfused(
                model, a, b, idx, None, None, None, False
            )
            loss = y.float().square().mean()
            # The regular forward and recompute both use the same math helper.
            # Only direct recompute consumes a fresh gathered KV leaf.
            g = torch.autograd.grad(loss, (a, b, s))
            did_accum = any(
                call.args[1].requires_grad and call.args[1].is_leaf for call in core.call_args_list
            )
        return y, loss, g, did_accum

    prior = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(deterministic)
    try:
        ref, loss, expected, native = run(False)
        out, result, actual, got = run(True)
        assert not native and got == enabled
        assert torch.equal(out, ref) and torch.equal(result, loss)
        assert torch.equal(actual[0], expected[0]) and torch.equal(actual[2], expected[2])
        delta = (actual[1].float() - expected[1].float()).norm()
        assert delta <= 3e-5 * expected[1].float().norm()
    finally:
        torch.use_deterministic_algorithms(prior, warn_only=prior_warn)
