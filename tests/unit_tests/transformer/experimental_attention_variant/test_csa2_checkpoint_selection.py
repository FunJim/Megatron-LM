# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU coverage for the lifetime and ownership of native CSA2 replay selections."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.experimental_attention_variant.csa_utils.csa2_checkpoint import (
    cached_native_selection,
    checkpoint_selection_scope,
)


@pytest.fixture
def selection():
    calls = []
    published = []
    indexer = object()
    layout = SimpleNamespace(cp_rank=0, cp_size=2, max_seqlen=16, cu_seqlens=torch.tensor([0, 4]))
    compressed = SimpleNamespace(ratio=1)

    @cached_native_selection
    def select(
        indexer,
        q,
        k,
        weights,
        *,
        candidates,
        thd_layout,
        compressed_layout,
        return_candidates,
        candidate_scoring=False,
    ):
        calls.append(q.tolist())
        topk = q.round().int()
        return topk, SimpleNamespace(indices=topk + 1, lengths=topk + 2, block_size=8)

    def group(x, replay_layout=None):
        current_layout = replay_layout if replay_layout and torch.is_grad_enabled() else layout
        with torch.no_grad():
            selected, blocks = select(
                indexer,
                x,
                x,
                x,
                candidates=None,
                thd_layout=current_layout,
                compressed_layout=compressed,
                return_candidates=True,
            )
            # Weak references let the test detect tensors retained past their checkpoint.
            published.append(
                tuple(weakref.ref(t) for t in (selected, blocks.indices, blocks.lengths))
            )
        return (x * selected).sum()

    return group, calls, published, layout


def test_out_of_order_replay_keeps_microbatch_ownership_and_releases_results(selection):
    group, calls, published, _ = selection
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    b = torch.tensor([5.0, 7.0], requires_grad=True)
    out_a = checkpoint(checkpoint_selection_scope(group), a, use_reentrant=True)
    out_b = checkpoint(checkpoint_selection_scope(group), b, use_reentrant=True)
    assert len(calls) == 2 and all(ref() is not None for row in published for ref in row)

    out_b.backward(retain_graph=True)
    out_a.backward()
    assert calls == [a.tolist(), b.tolist()]
    assert torch.equal(a.grad, a) and torch.equal(b.grad, b)
    assert published[:2] == published[2:][::-1]
    assert all(ref() is None for row in published for ref in row)

    out_b.backward()
    assert calls == [a.tolist(), b.tolist(), b.tolist()]
    assert torch.equal(b.grad, 2 * b)


@pytest.mark.parametrize(
    'invalidate', ['geometry', 'topk', 'candidate_indices', 'candidate_lengths']
)
def test_replay_recomputes_when_cached_selection_is_no_longer_valid(selection, invalidate):
    group, calls, published, layout = selection
    replay_layout = SimpleNamespace(**{**vars(layout), 'max_seqlen': 32})
    x = torch.tensor([3.0, 4.0], requires_grad=True)
    scoped = checkpoint_selection_scope(
        lambda x: group(x, replay_layout if invalidate == 'geometry' else None)
    )
    y = checkpoint(scoped, x, use_reentrant=True)
    if invalidate != 'geometry':
        published[0][['topk', 'candidate_indices', 'candidate_lengths'].index(invalidate)]().zero_()
    y.backward()
    assert calls == [x.tolist(), x.tolist()]
    assert torch.equal(x.grad, x)


@pytest.mark.parametrize(
    "forward_scoring,replay_scoring", [(False, False), (True, True), (False, True), (True, False)]
)
def test_candidate_scoring_setting_is_part_of_native_replay_key(forward_scoring, replay_scoring):
    calls = []
    indexer = object()
    layout = SimpleNamespace(cp_rank=0, cp_size=1, max_seqlen=8, cu_seqlens=torch.tensor([0, 8]))
    compressed = SimpleNamespace(ratio=1)

    @cached_native_selection
    def select(indexer, q, k, weights, *, candidate_scoring, **kwargs):
        calls.append(candidate_scoring)
        return torch.full_like(q, 2 if candidate_scoring else 1, dtype=torch.int32), None

    def group(x):
        setting = replay_scoring if torch.is_grad_enabled() else forward_scoring
        with torch.no_grad():
            indices, _ = select(
                indexer,
                x,
                x,
                x,
                candidates=None,
                thd_layout=layout,
                compressed_layout=compressed,
                return_candidates=False,
                candidate_scoring=setting,
            )
        return (x * indices).sum()

    x = torch.ones(2, requires_grad=True)
    checkpoint(checkpoint_selection_scope(group), x, use_reentrant=True).backward()
    assert calls == (
        [forward_scoring]
        if forward_scoring == replay_scoring
        else [forward_scoring, replay_scoring]
    )
    assert torch.equal(x.grad, torch.full_like(x, 2 if replay_scoring else 1))
