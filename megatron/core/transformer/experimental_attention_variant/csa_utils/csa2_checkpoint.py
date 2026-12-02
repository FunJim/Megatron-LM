# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Reuse the integer result of one native CSA2 selection on checkpoint replay."""

from contextvars import ContextVar
from functools import wraps
from typing import Callable, TypeVar

import torch

_F = TypeVar("_F", bound=Callable)
_scope: ContextVar = ContextVar("csa2_checkpoint_selection", default=None)


def checkpoint_selection_scope(forward: _F) -> _F:
    """Bind a separate cache to each reentrant checkpoint invocation."""
    selections = {}

    @wraps(forward)
    def wrapped(*args, **kwargs):
        # Only the checkpoint boundary distinguishes the two phases. The indexer
        # itself runs without gradients during both calls.
        replay = torch.is_grad_enabled()
        token = _scope.set((replay, selections))
        try:
            return forward(*args, **kwargs)
        finally:
            _scope.reset(token)
            if replay:
                selections.clear()

    return wrapped  # type: ignore[return-value]


def _selected_tensors(result):
    indices, blocks = result
    return (indices,) if blocks is None else (indices, blocks.indices, blocks.lengths)


def cached_native_selection(select: _F) -> _F:
    """Cache only detached integer outputs; preserve the native path on a miss."""

    @wraps(select)
    def wrapped(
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
        scope = _scope.get()
        # Inference tensors lack a mutation counter. Our cache is for training.
        if scope is None or torch.is_inference_mode_enabled():
            return select(
                indexer,
                q,
                k,
                weights,
                candidates=candidates,
                thd_layout=thd_layout,
                compressed_layout=compressed_layout,
                return_candidates=return_candidates,
                candidate_scoring=candidate_scoring,
            )
        replay, selections = scope
        geometry = (
            q.shape,
            k.shape,
            weights.shape,
            q.dtype,
            q.device,
            thd_layout.cp_rank,
            thd_layout.cp_size,
            thd_layout.max_seqlen,
            thd_layout.cu_seqlens.shape,
            compressed_layout.ratio,
            return_candidates,
            candidate_scoring,
        )
        if replay:
            entry = selections.pop(indexer, None)
            if entry is not None:
                prior_geometry, result, versions = entry
                if prior_geometry == geometry and versions == tuple(
                    tensor._version for tensor in _selected_tensors(result)
                ):
                    return result
        result = select(
            indexer,
            q,
            k,
            weights,
            candidates=candidates,
            thd_layout=thd_layout,
            compressed_layout=compressed_layout,
            return_candidates=return_candidates,
            candidate_scoring=candidate_scoring,
        )
        if not replay:
            tensors = _selected_tensors(result)
            if indexer in selections:
                # A normal Hybrid group calls each layer only once. If a caller
                # deviates, don't risk reusing one occurrence for another.
                selections[indexer] = None
            elif all(t.dtype == torch.int32 and not t.requires_grad for t in tensors):
                selections[indexer] = (geometry, result, tuple(t._version for t in tensors))
        return result

    return wrapped  # type: ignore[return-value]
