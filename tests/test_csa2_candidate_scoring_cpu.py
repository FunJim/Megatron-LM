# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only real native indexer candidate-scoring regression; run with --noconftest.

No distributed initialization, CUDA allocation, or installed pytest dependency
is required beyond a pytest import supplied by the caller's PYTHONPATH.
"""

import os
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from megatron.core.fusions import fused_csa2_indexer as scoring
from megatron.core.transformer.experimental_attention_variant import csa2 as runtime
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_candidates import (
    CSA2CandidateBlocks,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_context_parallel import (
    build_csa2_cp_compression_layout,
)
from tests.test_csa2_candidate_scoring_dynamic import (
    _assert_exact_scores,
    _check_dynamic_specialization,
    _geometry,
    _packs,
    _require_candidate_scores,
)
from tests.unit_tests.transformer.experimental_attention_variant.test_csa2_native_chunking import (
    _FrequencyTable,
    _indexer,
    _layout,
)


@pytest.fixture(autouse=True)
def _execution_switches(monkeypatch):
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "0")
    monkeypatch.delenv("MCORE_CSA2_INDEXER_SORT_ROWS", raising=False)


def _case(kind="thd", ratio=1, dtype=torch.bfloat16, chunk=7):
    torch.manual_seed(42)
    indexer = _indexer(ratio).to(dtype)
    indexer.config.csa_query_chunk_size = chunk
    if kind == "sbhd":
        shape, compressed = (43, 2), None
        layout = None
        keys = 43 // ratio
        candidate_shape = (2, 43)
    else:
        layout = _layout([17, 16, 0, 3], [20, 20, 0, 4], tail=4)
        compressed = layout.for_compression(ratio)
        shape = (layout.total_tokens, 1)
        keys = compressed.capacity
        candidate_shape = (layout.total_tokens,)
    ids = torch.full((*candidate_shape, 3), -1, dtype=torch.int32)
    rows = ids.reshape(-1, 3)
    rows[:, :2] = torch.tensor([0, 2], dtype=torch.int32)
    rows[::3, 1] = 1  # candidates really vary by query (and by SBHD batch)
    rows[::5] = -1
    candidates = CSA2CandidateBlocks(ids, (ids >= 0).sum(-1).int(), 2)
    x = torch.randn(*shape, 6, dtype=dtype)
    qr = torch.randn(*shape, 4, dtype=dtype)
    qr[::4] = 0  # tie order must remain physical, independent of candidate order
    latent = torch.randn(keys, 1 if layout else 2, 8, dtype=dtype)
    kwargs = dict(candidates=candidates, thd_layout=layout, compressed_layout=compressed)
    return indexer, (x, qr, latent, _FrequencyTable()), kwargs


@pytest.mark.parametrize("kind", ["thd", "sbhd"])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("chunk", [0, 7])
@pytest.mark.parametrize("topk", [0, 5, 100])
def test_actual_indexer_selection_scores_and_export_are_exact(
    monkeypatch, kind, ratio, dtype, chunk, topk
):
    model, args, kwargs = _case(kind, ratio, dtype, chunk)
    model.topk = topk
    originals = [t.clone() for t in args[:3]]
    scores = []
    original_score = model._score_projected

    def record_scores(*a, **kw):
        result = original_score(*a, **kw)
        scores.append(result.clone())
        return result

    with torch.no_grad(), patch.object(model, "_score_projected", record_scores):
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs, return_candidates=True)
        expected_scores, scores = scores, []
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        with patch.object(
            runtime, "candidate_projected_scores", wraps=scoring.candidate_projected_scores
        ) as helper:
            actual = model.forward_with_scores(*args, **kwargs, return_candidates=True)
    assert helper.called == (ratio == 1)
    assert len(expected_scores) == len(scores)
    for left, right in zip(expected_scores, scores):
        assert torch.equal(left, right), "NO_GO: native FP32 candidate score differs from dense"
    assert torch.equal(actual[0], expected[0])
    assert actual[1] is expected[1] is None
    assert torch.equal(actual[2].indices, expected[2].indices)
    assert torch.equal(actual[2].lengths, expected[2].lengths)
    for before, after in zip(originals, args[:3]):
        assert torch.equal(before, after)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_consecutive_thd_packs_keep_scores_indices_and_exports_exact(
    monkeypatch, ratio, cp_size, cp_rank
):
    """Reuse one Indexer across changing pack lengths and global CP key layouts."""
    torch.manual_seed(43)
    model = _indexer(ratio).to(torch.bfloat16)
    model.cp_group = torch.distributed.ProcessGroup(cp_rank, cp_size)
    packs = [
        ([17, 16, 0, 3], [20, 20, 0, 4], 4, 3, 7),
        ([29, 5, 18], [32, 8, 20], 4, 4, 5),
        ([0, 13, 7, 21], [0, 16, 12, 24], 4, 2, 3),
    ]
    first = None
    with torch.no_grad():
        for real, padded, tail, slots, chunk in [*packs, packs[0]]:
            layout = _layout(real, padded, tail=tail)
            span = layout.total_tokens // cp_size
            section = slice(cp_rank * span, (cp_rank + 1) * span)
            layout = replace(
                layout,
                total_tokens=span,
                cp_rank=cp_rank,
                cp_size=cp_size,
                sequence_ids=layout.sequence_ids[section],
                position_ids=layout.position_ids[section],
                valid_tokens=layout.valid_tokens[section],
            )
            compressed = layout.for_compression(ratio)
            assert compressed.cp_size == 1  # keys remain in global physical order
            assert not layout.valid_tokens.all() and not compressed.valid_groups.all()
            assert span % chunk != 0
            ids = torch.full((span, slots), -1, dtype=torch.int32)
            ids[:, :2] = torch.tensor([0, 2], dtype=torch.int32)
            ids[::3, 1] = 1
            ids[::5] = -1
            candidates = CSA2CandidateBlocks(ids, (ids >= 0).sum(-1).int(), 2)
            args = (
                torch.randn(span, 1, 6, dtype=torch.bfloat16),
                torch.randn(span, 1, 4, dtype=torch.bfloat16),
                None,
                _FrequencyTable(),
            )
            args[1][::4] = 0
            kwargs = dict(
                candidates=candidates,
                thd_layout=layout,
                compressed_layout=compressed,
                indexer_k=torch.randn(compressed.capacity, 1, 6, dtype=torch.bfloat16),
            )
            # Replay the first inputs after other packings to catch stale state.
            if first is None:
                first = (args, kwargs)
            elif (real, padded, tail, slots, chunk) == packs[0]:
                args, kwargs = first
            model.config.csa_query_chunk_size = chunk
            scores = []
            original_score = model._score_projected

            def record_scores(*a, **kw):
                result = original_score(*a, **kw)
                scores.append(result.clone())
                return result

            def candidate_scores(*a, **kw):
                result = scoring.candidate_projected_scores(*a, **kw)
                assert result is not None, "NO_GO: changing THD pack fell back to dense scoring"
                return result

            with patch.object(model, "_score_projected", record_scores):
                monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
                expected = model.forward_with_scores(*args, **kwargs, return_candidates=True)
                expected_scores, scores = scores, []
                monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
                with patch.object(
                    runtime, "candidate_projected_scores", side_effect=candidate_scores
                ) as helper:
                    actual = model.forward_with_scores(*args, **kwargs, return_candidates=True)
            assert helper.called == (ratio == 1)
            assert len(expected_scores) == len(scores) > 1
            for left, right in zip(expected_scores, scores):
                assert torch.equal(left, right), "NO_GO: changing THD pack score differs from dense"
            assert torch.equal(actual[0], expected[0])
            assert actual[1] is expected[1] is None
            assert (actual[0][~layout.valid_tokens] == -1).all()
            assert torch.equal(actual[2].indices, expected[2].indices)
            assert torch.equal(actual[2].lengths, expected[2].lengths)


@pytest.mark.parametrize("kind", ["thd", "sbhd"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("supervised", [True, False])
def test_grad_enabled_and_supervision_keep_dense_graph(monkeypatch, kind, dtype, supervised):
    model, args, kwargs = _case(kind, dtype=dtype)
    inputs = [t.detach().requires_grad_() for t in args[:3]]
    leaves = (*inputs, *model.parameters())
    results = []
    for flag in ["0", "1"]:
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", flag)
        with patch.object(
            runtime, "candidate_projected_scores", wraps=scoring.candidate_projected_scores
        ) as helper:
            indices, scores, _ = model.forward_with_scores(
                *inputs, args[3], **kwargs, return_scores=supervised
            )
            assert not helper.called
            if supervised:
                loss = scores.masked_fill(~scores.isfinite(), 0).square().sum()
                grads = torch.autograd.grad(loss, leaves, allow_unused=True)
            else:
                grads = None
            results.append((indices, scores, grads))
    assert torch.equal(results[0][0], results[1][0])
    if supervised:
        assert results[1][1].requires_grad
        assert torch.equal(results[0][1], results[1][1])
        for left, right in zip(results[0][2], results[1][2]):
            assert (left is None and right is None) or torch.equal(left, right)


@pytest.mark.parametrize("supervision_request", ["return_scores", "return_loss_inputs"])
def test_no_grad_supervision_requests_still_dense(supervision_request):
    model, args, kwargs = _case()
    with torch.no_grad(), patch.object(runtime, "candidate_projected_scores") as helper:
        result = model.forward_with_scores(*args, **kwargs, **{supervision_request: True})
    assert result[1] is not None
    helper.assert_not_called()


@pytest.mark.parametrize("candidate_kind", ["none", "dense", "many"])
def test_full_dense_mask_and_wide_candidates_keep_original_path(monkeypatch, candidate_kind):
    model, args, kwargs = _case()
    candidates = kwargs["candidates"]
    if candidate_kind == "none":
        kwargs["candidates"] = None
    elif candidate_kind == "dense":
        kwargs["candidates"] = candidates.to_mask(
            args[2].shape[0],
            thd_layout=kwargs["thd_layout"],
            compressed_layout=kwargs["compressed_layout"],
        )
    else:
        # A large static candidate buffer makes sparse gather more expensive
        # than dense; valid IDs remain identical to legacy to_mask.
        ids = torch.cat(
            (candidates.indices, candidates.indices.new_full((args[0].shape[0], 30), -1)), -1
        )
        kwargs["candidates"] = replace(candidates, indices=ids)
    with torch.no_grad():
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs)[0]
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        with patch.object(
            runtime, "candidate_projected_scores", wraps=scoring.candidate_projected_scores
        ) as helper:
            actual = model.forward_with_scores(*args, **kwargs)[0]
    assert torch.equal(expected, actual)
    assert helper.called == (candidate_kind == "many")


@pytest.mark.parametrize(
    "fault", ["duplicate", "unsorted", "lengths", "negative", "oob", "dtype", "shape", "block_size"]
)
def test_candidate_metadata_is_fail_closed_but_default_legacy_is_unchanged(monkeypatch, fault):
    model, args, kwargs = _case(chunk=0)
    candidates = kwargs["candidates"]
    ids, lengths = candidates.indices.clone(), candidates.lengths.clone()
    ids[1] = torch.tensor([0, 2, -1])
    lengths[1] = 2
    if fault == "duplicate":
        ids[1] = torch.tensor([0, 0, -1])
    elif fault == "unsorted":
        ids[1] = torch.tensor([2, 0, -1])
    elif fault == "lengths":
        lengths[1] = 1
    elif fault == "negative":
        ids[1, 2] = -2
    elif fault == "oob":
        ids[1, 1] = 100
    elif fault == "dtype":
        ids = ids.long()
    elif fault == "shape":
        lengths = lengths[:-1]
    kwargs["candidates"] = replace(
        candidates, indices=ids, lengths=lengths, block_size=0 if fault == "block_size" else 2
    )
    with torch.no_grad(), pytest.raises(ValueError, match="candidate"):
        model.forward_with_scores(*args, **kwargs)
    if fault in ["duplicate", "unsorted", "lengths", "negative"]:
        # to_mask historically deduplicates IDs, ignores lengths and accepts
        # all negatives. We preserve that behavior with the switch disabled.
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        with torch.no_grad():
            model.forward_with_scores(*args, **kwargs)


@pytest.mark.parametrize("fault", ["sequence", "position", "prefix", "capacity", "validity"])
def test_illegal_thd_mapping_metadata_fails_closed(fault):
    model, args, kwargs = _case(chunk=0)
    compressed = kwargs["compressed_layout"]
    if fault == "sequence":
        values = compressed.sequence_ids.clone()
        values[0] = 100
        compressed = replace(compressed, sequence_ids=values)
    elif fault == "position":
        values = compressed.position_ids.clone()
        values[0] += 2
        compressed = replace(compressed, position_ids=values)
    elif fault == "prefix":
        values = compressed.cu_seqlens_padded.clone()
        values[1] += 1
        compressed = replace(compressed, cu_seqlens_padded=values)
    elif fault == "capacity":
        compressed = replace(compressed, capacity=compressed.capacity + 1)
    elif fault == "validity":
        compressed = replace(compressed, valid_groups=compressed.valid_groups.int())
    kwargs["compressed_layout"] = compressed
    with (
        torch.no_grad(),
        pytest.raises((ValueError, RuntimeError), match="THD|layout|compression|boolean masks"),
    ):
        model.forward_with_scores(*args, **kwargs)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("cp_size,cp_rank", [(2, 0), (2, 1), (4, 3)])
@pytest.mark.parametrize("local_keys", [False, True])
def test_cp_global_physical_mapping_and_local_compact_fallback(
    monkeypatch, ratio, cp_size, cp_rank, local_keys
):
    layout = _layout([17, 15], [20, 20])
    span = layout.total_tokens // cp_size
    section = slice(cp_rank * span, (cp_rank + 1) * span)
    layout = replace(
        layout,
        total_tokens=span,
        cp_rank=cp_rank,
        cp_size=cp_size,
        sequence_ids=layout.sequence_ids[section],
        position_ids=layout.position_ids[section],
        valid_tokens=layout.valid_tokens[section],
    )
    compressed = (
        build_csa2_cp_compression_layout(layout, ratio, 2).local
        if local_keys
        else layout.for_compression(ratio)
    )
    model = _indexer(ratio).to(torch.bfloat16)
    model.cp_group = torch.distributed.ProcessGroup(cp_rank, cp_size)
    model.config.csa_query_chunk_size = 3
    args = (
        torch.randn(span, 1, 6, dtype=torch.bfloat16),
        torch.randn(span, 1, 4, dtype=torch.bfloat16),
        None,
        _FrequencyTable(),
    )
    ids = torch.tensor([[0, 2, -1]], dtype=torch.int32).expand(span, -1)
    kwargs = dict(
        candidates=CSA2CandidateBlocks(ids, torch.full((span,), 2, dtype=torch.int32), 2),
        thd_layout=layout,
        compressed_layout=compressed,
        indexer_k=torch.randn(compressed.capacity, 1, 6, dtype=torch.bfloat16),
    )
    with torch.no_grad():
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs)[0]
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        actual = model.forward_with_scores(*args, **kwargs)[0]
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("tokens,keys,topk", [(0, 0, 5), (0, 3, 5), (3, 0, 5), (3, 3, 0)])
def test_empty_q_k_and_topk0_match_original(monkeypatch, tokens, keys, topk):
    model = _indexer(1).to(torch.bfloat16)
    model.topk = topk
    q = torch.randn(tokens, 2, 2, 6, dtype=torch.bfloat16)
    k = torch.randn(keys, 2, 6, dtype=torch.bfloat16)
    weights = torch.randn(tokens, 2, 2, dtype=torch.bfloat16)
    candidates = CSA2CandidateBlocks(
        torch.full((2, tokens, 0), -1, dtype=torch.int32),
        torch.zeros(2, tokens, dtype=torch.int32),
        2,
    )
    args = (torch.zeros(tokens, 2, 6), torch.zeros(tokens, 2, 4), None, _FrequencyTable())
    with patch.object(model, "_project_inputs", return_value=(q, k, weights)), torch.no_grad():
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, candidates=candidates)[0]
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        actual = model.forward_with_scores(*args, candidates=candidates)[0]
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("changed_input", ["q", "k", "weights"])
def test_mixed_fp32_storage_never_infers_bf16_provenance(monkeypatch, changed_input):
    model, args, kwargs = _case(chunk=0)
    with torch.no_grad():
        projected = list(
            model._project_inputs(
                *args,
                thd_layout=kwargs["thd_layout"],
                compressed_layout=kwargs["compressed_layout"],
            )
        )
        projected[["q", "k", "weights"].index(changed_input)] = projected[
            ["q", "k", "weights"].index(changed_input)
        ].float()
        with patch.object(model, "_project_inputs", return_value=projected):
            monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
            expected = model.forward_with_scores(*args, **kwargs)[0]
            monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
            actual = model.forward_with_scores(*args, **kwargs)[0]
        assert (
            scoring.candidate_projected_scores(
                *projected,
                kwargs["candidates"].indices,
                kwargs["candidates"].lengths,
                2,
                1,
                0,
                thd_layout=kwargs["thd_layout"],
                compressed_layout=kwargs["compressed_layout"],
            )
            is None
        )
    assert torch.equal(expected, actual)


def test_byte_budget_falls_back_before_gather(monkeypatch):
    model, args, kwargs = _case()
    with torch.no_grad():
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs)[0]
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        monkeypatch.setattr(scoring, "_CANDIDATE_SCORING_MAX_BYTES", 1)
        actual = model.forward_with_scores(*args, **kwargs)[0]
    assert torch.equal(expected, actual)


def test_fusion_keeps_original_bf16_keys_for_streamed_candidates(monkeypatch):
    model, args, kwargs = _case(chunk=7)
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", "1")
    seen = []
    original = scoring.candidate_projected_scores

    def record(*a, **kw):
        result = original(*a, **kw)
        seen.append((a[1].dtype, result is not None))
        return result

    with torch.no_grad():
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "0")
        expected = model.forward_with_scores(*args, **kwargs)[0]
        monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", "1")
        with patch.object(runtime, "candidate_projected_scores", record):
            actual = model.forward_with_scores(*args, **kwargs)[0]
    assert torch.equal(expected, actual)
    assert seen and all(dtype == torch.bfloat16 and used for dtype, used in seen)


def test_all_padding_thd_remains_all_masked(monkeypatch):
    model, args, kwargs = _case(chunk=0)
    layout = _layout([0, 0], [20, 20], tail=4)
    compressed = layout.for_compression(1)
    q = torch.randn(layout.total_tokens, 2, 6, dtype=torch.bfloat16)
    k = torch.randn(compressed.capacity, 6, dtype=torch.bfloat16)
    weights = torch.randn(layout.total_tokens, 2, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2, -1]], dtype=torch.int32).expand(layout.total_tokens, -1)
    candidates = CSA2CandidateBlocks(
        ids, torch.full((layout.total_tokens,), 2, dtype=torch.int32), 2
    )
    with torch.no_grad():
        expected = model._score_projected(
            q, k, weights, candidates=candidates, thd_layout=layout, compressed_layout=compressed
        )
        actual = model._score_projected(
            q,
            k,
            weights,
            candidates=candidates,
            thd_layout=layout,
            compressed_layout=compressed,
            candidate_scoring=True,
        )
    assert torch.equal(expected, actual) and actual.isneginf().all()
    assert (model.select_indices(actual) == -1).all()


class _GatherProbe(TorchDispatchMode):
    def __init__(self):
        self.max_rows = 0
        self.widths = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.bmm.default and args[0].shape[-2] == 2:
            self.max_rows = max(self.max_rows, args[0].shape[0])
            self.widths.append(args[1].shape[-1])
        return func(*args, **(kwargs or {}))


def test_candidate_gather_and_matmul_are_query_chunk_bounded(monkeypatch):
    model, args, kwargs = _case(chunk=0)
    probe = _GatherProbe()
    monkeypatch.setattr(scoring, "_CANDIDATE_SCORING_ROWS", 3)
    with torch.no_grad(), probe:
        model.forward_with_scores(*args, **kwargs)
    assert 0 < probe.max_rows <= 3
    assert probe.widths and max(probe.widths) == 6


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("invalid", ["", "true", "-1", "2", "1 "])
def test_invalid_switch_rejected_before_any_projection(monkeypatch, ratio, invalid):
    model, args, kwargs = _case(ratio=ratio)
    monkeypatch.setenv("MCORE_CSA2_CANDIDATE_SCORING", invalid)
    with (
        patch.object(model, "_project_inputs") as projection,
        pytest.raises(ValueError, match="must be 0 or 1"),
    ):
        model.forward_with_scores(*args, **kwargs)
    projection.assert_not_called()


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("MCORE_CSA2_CANDIDATE_SCORING")
    assert not scoring.candidate_scoring_enabled()


@pytest.mark.parametrize("kind", ["thd", "sbhd"])
def test_ratio2_direct_helper_returns_before_candidate_validation(kind):
    model, args, kwargs = _case(kind, ratio=2, chunk=0)
    with torch.no_grad():
        q, k, weights = model._project_inputs(
            *args, thd_layout=kwargs["thd_layout"], compressed_layout=kwargs["compressed_layout"]
        )
        with patch.object(scoring, "_candidate_check", side_effect=AssertionError("candidate-scoring validation")):
            result = scoring.candidate_projected_scores(
                q,
                k,
                weights,
                torch.empty(0),
                torch.empty(0),
                0,
                2,
                0,
                thd_layout=kwargs["thd_layout"],
                compressed_layout=kwargs["compressed_layout"],
            )
        assert result is None
        with patch.object(runtime, "candidate_projected_scores") as helper:
            expected = model._score_projected(q, k, weights, **kwargs)
            actual = model._score_projected(q, k, weights, **kwargs, candidate_scoring=True)
        helper.assert_not_called()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("fusion", ["0", "1"])
def test_ratio2_chunked_selection_skips_candidate_scoring_and_keeps_fused_key_conversion(monkeypatch, fusion):
    model, args, kwargs = _case(ratio=2, chunk=7)
    monkeypatch.setenv("MCORE_CSA2_INDEXER_FUSION", fusion)
    with torch.no_grad():
        q, k, weights = model._project_inputs(
            *args, thd_layout=kwargs["thd_layout"], compressed_layout=kwargs["compressed_layout"]
        )
        expected, _ = model._select_projected_chunks(
            q, k, weights, **kwargs, return_candidates=False, candidate_scoring=False
        )
        seen = []
        original = model._score_projected

        def record(*values, **options):
            seen.append((values[1].dtype, options["candidate_scoring"]))
            return original(*values, **options)

        class KeyConversionProbe(TorchDispatchMode):
            conversions = 0

            def __torch_dispatch__(self, func, types, values=(), options=None):
                options = options or {}
                if (
                    func is torch.ops.aten._to_copy.default
                    and values[0].data_ptr() == k.data_ptr()
                    and tuple(values[0].shape) == tuple(k.shape)
                    and values[0].dtype == torch.bfloat16
                    and options.get("dtype") == torch.float32
                ):
                    self.conversions += 1
                return func(*values, **options)

        probe = KeyConversionProbe()
        with (
            probe,
            patch.object(runtime, "candidate_projected_scores") as helper,
            patch.object(model, "_score_projected", record),
        ):
            actual, _ = model._select_projected_chunks(
                q, k, weights, **kwargs, return_candidates=False, candidate_scoring=True
            )
        helper.assert_not_called()
        assert torch.equal(actual, expected)
        assert len(seen) > 1 and all(not enabled for _, enabled in seen)
        if fusion == "1":
            assert all(dtype == torch.float32 for dtype, _ in seen)
            assert probe.conversions == 1


@pytest.mark.parametrize("mode", ["_gpu", "_compile_only"])
def test_dynamic_candidate_scoring_acceptance_rejects_ratio2_before_execution(mode):
    from tests import test_csa2_candidate_scoring_dynamic as acceptance

    args = type("Args", (), {"ratio": 2})()
    with pytest.raises(ValueError, match="ratio 1 only"):
        getattr(acceptance, mode)([], args)


def _jit_kernel(name):
    jit = pytest.importorskip("triton.runtime.jit")
    kernel = getattr(scoring, name)
    if isinstance(kernel, jit.JITFunction):
        return kernel
    # Interpreter mode replaces JITFunction but retains the real decorator kwargs.
    return jit.JITFunction(kernel.fn, **kernel.kwargs)


@pytest.mark.parametrize(
    "name,dynamic,fixed",
    [
        (
            "_candidate_dot",
            (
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
            ),
            ("IS_THD", "H", "D", "BLOCK_SIZE", "HM", "KD", "BN", "CONTIGUOUS_THD_QK"),
        ),
        (
            "_candidate_scatter",
            (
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
            ),
            ("IS_THD", "BLOCK_SIZE", "BLOCK"),
        ),
        ("_candidate_relu_weight_inplace", ("size", "keys"), ("BLOCK",)),
    ],
)
def test_candidate_jit_runtime_params_and_binder_keys_do_not_specialize(name, dynamic, fixed):
    """Exercise the real CPU argument binder, not compilation or a CUDA launch."""
    jit = pytest.importorskip("triton.runtime.jit")
    backend = pytest.importorskip("triton.backends.compiler").BaseBackend
    kernel = _jit_kernel(name)
    params = {p.name: p for p in kernel.params}
    assert set(dynamic) <= params.keys()
    assert {p.name for p in kernel.params if p.is_constexpr} == set(fixed)
    assert {p.name for p in kernel.params if p.do_not_specialize} == set(dynamic)
    for param in dynamic:
        assert not params[param].is_constexpr
        assert params[param].do_not_specialize
    # No launch boundary may reintroduce tuples whose elements Triton specializes
    # independently even when the tuple's KernelParam says do_not_specialize.
    assert not {"Q_STRIDES", "K_STRIDES", "ID_STRIDES", "META_STRIDES"} & params.keys()
    pointer = torch.empty(1, dtype=torch.float32)
    values = {p.name: pointer for p in kernel.params}
    values.update({param: 32 for param in dynamic})
    values.update({param: 16 for param in fixed})
    binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)

    def bind_key(arguments):
        bound, specialization, options = binder(**arguments, num_warps=4, enable_fp_fusion=False)
        assert all(bound[param] == arguments[param] for param in dynamic)
        # JITFunction.run uses the specialization and launch options as its key.
        return str(specialization) + str(options)

    expected_key = bind_key(values)
    for param in dynamic:
        for value in [0, 1, 16, 49]:
            changed = dict(values, **{param: value})
            assert bind_key(changed) == expected_key, f"{name}.{param} specialized value {value}"
    for value in [0, 1, 16, 49]:
        changed = dict(values, **{param: value for param in dynamic})
        assert bind_key(changed) == expected_key
    for param in fixed:
        assert params[param].is_constexpr
        assert bind_key(dict(values, **{param: 32})) != expected_key


def test_relu_weight_kernel_keeps_original_specialization_and_body():
    kernel = _jit_kernel("_relu_weight_inplace")
    params = {p.name: p for p in kernel.params}
    assert tuple(params) == ("scores", "weights", "size", "keys", "BLOCK")
    assert {p.name for p in kernel.params if p.is_constexpr} == {"keys", "BLOCK"}
    assert not any(p.do_not_specialize for p in kernel.params)
    expected = (
        "index = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)",
        "value = tl.load(scores + index, index < size, other=0)",
        "weight = tl.load(weights + index // keys, index < size, other=0)",
        "rectified = tl.where(value < 0.0, 0.0, value)",
        "tl.store(scores + index, rectified * weight, index < size)",
    )
    body = tuple(line.strip() for line in kernel.src.splitlines()[1:] if line.strip())
    assert body == expected
    candidate = _jit_kernel("_candidate_relu_weight_inplace")
    assert "index // keys" not in candidate.src
    assert "weight_row = tl.program_id(1).to(tl.int64)" in candidate.src
    assert "rectified = tl.where(value < 0.0, 0.0, value)" in candidate.src
    assert "tl.store(scores + index, rectified * weight, valid)" in candidate.src


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or scoring.triton is None,
    reason="CPU kernel addressing test requires TRITON_INTERPRET=1; not CUDA acceptance",
)
@pytest.mark.parametrize("kind", ["thd", "sbhd"])
@pytest.mark.parametrize("ratio", [1])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("tile_case", ["partial", "all_invalid", "invalid_tail_tile"])
def test_cpu_interpreter_candidate_dot_scatter_addressing(kind, ratio, strided, tile_case):
    """Run actual Triton kernel bodies on CPU, including invalid-slot collisions.

    This tests mapping, stride/pad handling and the native head sum only. It is
    deliberately not a substitute for actual CUDA SGEMM/numerical/perf acceptance.
    """
    model, args, kwargs = _case(kind, ratio, chunk=0)
    with torch.no_grad():
        projected = model._project_inputs(
            *args, thd_layout=kwargs["thd_layout"], compressed_layout=kwargs["compressed_layout"]
        )
        q, k, weights = [torch.randint(-3, 4, t.shape).to(torch.bfloat16) for t in projected]
        q = torch.cat((q[:1], q), dim=0)[1:]
        k = torch.cat((k[:1], k), dim=0)[1:]
        assert q.storage_offset() > 0 and k.storage_offset() > 0
        if strided:
            q = q.transpose(-1, -2).contiguous().transpose(-1, -2)
            k = k.repeat_interleave(2, -1)[..., ::2]
            weights = weights.transpose(0, -1).contiguous().transpose(0, -1)
        candidates = kwargs["candidates"]
        if tile_case == "all_invalid":
            candidates = replace(
                candidates,
                indices=torch.full_like(candidates.indices, -1),
                lengths=torch.zeros_like(candidates.lengths),
            )
        elif tile_case == "invalid_tail_tile":
            padding = candidates.indices.new_full((*candidates.indices.shape[:-1], 14), -1)
            candidates = replace(candidates, indices=torch.cat((candidates.indices, padding), -1))
        kwargs = dict(kwargs, candidates=candidates)
        ids = candidates.indices
        if strided:
            ids = ids.repeat_interleave(2, -1)[..., ::2]
        flat_ids = ids.reshape(-1, ids.shape[-1])
        layout, compressed = kwargs["thd_layout"], kwargs["compressed_layout"]
        is_thd = layout is not None
        assert scoring._candidate_contiguous_thd_qk(q, k, is_thd) is (is_thd and not strided)
        heads, dim = q.shape[-2:]
        width = ids.shape[-1] * candidates.block_size
        expected = model._score_projected(q, k, weights, **kwargs)
        actual = torch.full_like(expected, -torch.inf)
        if is_thd:
            metadata = (
                layout.sequence_ids,
                layout.position_ids,
                layout.valid_tokens,
                compressed.cu_seqlens_padded,
                compressed.sequence_ids,
                compressed.position_ids,
                compressed.valid_groups,
            )
            if strided:
                metadata = tuple(
                    t.repeat_interleave(i + 2)[:: i + 2] for i, t in enumerate(metadata)
                )
            q_strides = (q.stride(0), 0, q.stride(1), q.stride(2))
            k_strides = (k.stride(0), 0, k.stride(1))
        else:
            metadata = (ids,) * 7
            q_strides, k_strides = q.stride(), k.stride()
        common = dict(
            IS_THD=is_thd,
            QUERY_COUNT=q.shape[0],
            C=width,
            BLOCK_SIZE=candidates.block_size,
            LOCAL_WIDTH=compressed.max_seqlen if is_thd else k.shape[0],
            KEY_COUNT=k.shape[0],
            NUM_SEQUENCES=compressed.cu_seqlens_padded.numel() - 1 if is_thd else 0,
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
        assert flat_ids.shape[0] % 7 != 0
        assert width % 32 != 0 and width % 256 != 0
        for start in range(0, flat_ids.shape[0], 7):
            count = min(7, flat_ids.shape[0] - start)
            dots = torch.full((count, heads, width), torch.nan, dtype=torch.float32)
            scoring._candidate_dot[(count, scoring.triton.cdiv(width, 32))](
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
                HM=max(16, scoring.triton.next_power_of_2(heads)),
                KD=max(16, scoring.triton.next_power_of_2(dim)),
                BN=32,
                CONTIGUOUS_THD_QK=scoring._candidate_contiguous_thd_qk(q, k, is_thd),
                **common,
            )
            assert torch.isfinite(dots).all()
            if tile_case == "all_invalid":
                assert torch.count_nonzero(dots) == 0
            elif tile_case == "invalid_tail_tile":
                assert torch.count_nonzero(dots[..., 32:]) == 0
            if is_thd:
                scaled = weights[start : start + count].float()
            else:
                rows = torch.arange(start, start + count)
                scaled = weights[rows % q.shape[0], rows // q.shape[0]].float()
            scaled = (scaled * (dim**-0.5 * heads**-0.5)).contiguous()
            assert dots.numel() % 1024 != 0
            scoring._candidate_relu_weight_inplace[
                (scoring.triton.cdiv(width, 1024), count * heads)
            ](dots, scaled, dots.numel(), width, BLOCK=1024, num_warps=4, enable_fp_fusion=False)
            values = dots.sum(dim=1)
            scoring._candidate_scatter[(count, scoring.triton.cdiv(width, 256))](
                values,
                actual.reshape(-1, k.shape[0]),
                flat_ids,
                *metadata,
                start,
                BLOCK=256,
                **common,
            )
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "name, parameter_name",
    [
        ("_candidate_dot", "C"),
        ("_candidate_scatter", "KEY_COUNT"),
        ("_candidate_relu_weight_inplace", "keys"),
    ],
)
def test_dynamic_acceptance_rejects_runtime_scalar_without_dns(name, parameter_name):
    jit = pytest.importorskip("triton.runtime.jit")
    backend = pytest.importorskip("triton.backends.compiler").BaseBackend
    kernel = _jit_kernel(name)
    values = {
        p.name: 16 if p.is_constexpr or p.do_not_specialize else torch.empty(16)
        for p in kernel.params
    }
    binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)
    specialization = binder(**values)[1]
    _check_dynamic_specialization(kernel, values, specialization)
    mutant = jit.JITFunction(
        kernel.fn,
        do_not_specialize=[
            p.name for p in kernel.params if p.do_not_specialize and p.name != parameter_name
        ],
        do_not_specialize_on_alignment=[
            p.name for p in kernel.params if p.do_not_specialize_on_alignment
        ],
    )
    mutant_binder = jit.create_function_from_signature(mutant.signature, mutant.params, backend)
    mutant_specialization = mutant_binder(**values)[1]
    index = next(i for i, p in enumerate(mutant.params) if p.name == parameter_name)
    assert mutant_specialization[index][0] == "i32"
    with pytest.raises(AssertionError, match="lost do_not_specialize"):
        _check_dynamic_specialization(mutant, values, mutant_specialization)


@pytest.mark.parametrize("name", ["_candidate_dot", "_candidate_scatter"])
def test_candidate_metadata_pointer_views_do_not_specialize_alignment(name):
    jit = pytest.importorskip("triton.runtime.jit")
    backend = pytest.importorskip("triton.backends.compiler").BaseBackend
    kernel = _jit_kernel(name)
    metadata = {
        "query_sequences",
        "query_positions",
        "query_valid",
        "prefixes",
        "key_sequences",
        "key_positions",
        "key_valid",
    }
    assert {p.name for p in kernel.params if p.do_not_specialize_on_alignment} == metadata
    storage = torch.empty(64, dtype=torch.bool)
    values = {
        p.name: 16 if p.is_constexpr or p.do_not_specialize else storage for p in kernel.params
    }
    binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)
    expected = binder(**values)[1]
    _check_dynamic_specialization(kernel, values, expected)
    for parameter in metadata:
        for offset in (0, 1, 15, 16, 17):
            changed = dict(values, **{parameter: storage[offset:]})
            actual = binder(**changed)[1]
            _check_dynamic_specialization(kernel, changed, actual)
            assert actual == expected
    mutant = jit.JITFunction(
        kernel.fn, do_not_specialize=[p.name for p in kernel.params if p.do_not_specialize]
    )
    mutant_binder = jit.create_function_from_signature(mutant.signature, mutant.params, backend)
    with pytest.raises(AssertionError, match="metadata pointer alignment specialized"):
        _check_dynamic_specialization(mutant, values, mutant_binder(**values)[1])
    changed = dict(values, query_valid=storage[1:])
    assert mutant_binder(**values)[1] != mutant_binder(**changed)[1]


@pytest.mark.parametrize("entry", [("i32", "D"), ("constexpr", 1)])
def test_dynamic_acceptance_rejects_specialized_scalar_signature(entry):
    jit = pytest.importorskip("triton.runtime.jit")
    backend = pytest.importorskip("triton.backends.compiler").BaseBackend
    kernel = _jit_kernel("_candidate_relu_weight_inplace")
    values = dict(scores=torch.empty(16), weights=torch.empty(16), size=16, keys=16, BLOCK=1024)
    binder = jit.create_function_from_signature(kernel.signature, kernel.params, backend)
    specialization = list(binder(**values)[1])
    specialization[2] = entry
    with pytest.raises(AssertionError, match="dynamic scalar specialized"):
        _check_dynamic_specialization(kernel, values, specialization)


def test_dynamic_acceptance_rejects_dense_fallback():
    value = torch.tensor([1.0])
    assert _require_candidate_scores(value) is value
    with pytest.raises(AssertionError, match="fell back to dense"):
        _require_candidate_scores(None)


def test_dynamic_acceptance_scores_remain_strict_even_for_one_ulp():
    expected = torch.tensor([-torch.inf, 0.0, 1.0, torch.inf])
    assert _assert_exact_scores(expected.clone(), expected)
    actual = expected.clone()
    actual[2] = torch.nextafter(actual[2], torch.tensor(torch.inf))
    assert torch.allclose(actual, expected)
    with pytest.raises(AssertionError, match="not bitwise exact.*max_abs_diff"):
        _assert_exact_scores(actual, expected)


@pytest.mark.parametrize("value", [torch.inf, torch.nan])
def test_dynamic_acceptance_rejects_nonfinite_score_difference(value):
    with pytest.raises(AssertionError, match="not bitwise exact"):
        _assert_exact_scores(torch.tensor([value]), torch.tensor([-torch.inf]))


@pytest.mark.parametrize("ratio", [1])
def test_dynamic_acceptance_default_packs_vary_sequences_width_and_multiple_chunks(ratio):
    packs, provenance = _packs(None, 16)
    assert provenance["kind"] == "synthetic_variable_packs"
    assert {len(pack) for pack in packs} == {1, 2, 3, 5}
    rows = [_geometry(pack, 16, ratio, 16, max(1, 8 - i % 3)) for i, pack in enumerate(packs)]
    assert len({row["candidate_width"] for row in rows}) == 3
    assert all(row["queries"] > 16 for row in rows)
    assert all(0 < row["candidate_width"] < row["keys"] for row in rows)


@pytest.mark.parametrize("is_thd", [False, True])
@pytest.mark.parametrize(
    "strided_q,strided_k", [(False, False), (True, False), (False, True), (True, True)]
)
def test_contiguous_thd_qk_guard_uses_actual_storage_layout(is_thd, strided_q, strided_k):
    q = torch.empty(17, 3, 8)
    k = torch.empty(23, 8)
    if strided_q:
        q = q.transpose(-1, -2).contiguous().transpose(-1, -2)
    if strided_k:
        k = k.repeat_interleave(2, -1)[:, ::2]
    assert scoring._candidate_contiguous_thd_qk(q, k, is_thd) is (
        is_thd and not strided_q and not strided_k
    )
    if not strided_q and not strided_k:
        assert q[1:].storage_offset() != 0 and k[1:].storage_offset() != 0
        assert scoring._candidate_contiguous_thd_qk(q[1:], k[1:], is_thd) is is_thd


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or scoring.triton is None,
    reason="pointwise kernel test requires TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("keys", [1, 7, 31, 1025])
def test_candidate_pointwise_2d_grid_preserves_tail_rows_and_guards(keys):
    size = 4 * keys + max(0, keys - 2)
    scores = torch.linspace(-2.0, 2.0, size + 17)
    weights = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    before = scores.clone()
    expected = before[:size].relu() * weights.repeat_interleave(keys)[:size]
    scoring._candidate_relu_weight_inplace[(scoring.triton.cdiv(keys, 1024), 7)](
        scores, weights, size, keys, BLOCK=1024, num_warps=4, enable_fp_fusion=False
    )
    assert torch.equal(scores[:size], expected)
    assert torch.equal(scores[size:], before[size:])


if __name__ == "__main__":
    raise SystemExit(pytest.main(["--noconftest", "-o", "addopts=", "-q", __file__]))
