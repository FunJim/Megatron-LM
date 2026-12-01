# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Invocation-local discrete selection reuse for native full CSA2 checkpoints.

No cache is attached to CSA2State, modules, or pipeline payloads. Only cloned
integer/boolean selections, candidates, layouts and scalar provenance survive
initial forward; floating activations and model tensors are never cloned.
The checkpoint engine, not grad mode or call counts, selects the execution phase.
"""

from __future__ import annotations

import math
import os
from contextvars import ContextVar
from dataclasses import dataclass, fields
from typing import Any, Callable

import torch

from .csa_utils.csa2_candidates import CSA2CandidateBlocks

_ACTIVE_SELECTION: ContextVar[SelectionCheckpoint | None] = ContextVar(
    "csa2_selection_checkpoint", default=None
)
_SCHEMA_VERSION = 2
_METADATA_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _geometry(tensor):
    if tensor is None:
        return None
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)


def _layout_provenance(layout):
    if layout is None:
        return None
    result = []
    for field in fields(layout):
        value = getattr(layout, field.name)
        if isinstance(value, torch.Tensor):
            # Exact integer/boolean snapshots below guard replacement as well as
            # mutation. Version counters alone cannot distinguish fresh tensors.
            value = _geometry(value)
        result.append((field.name, value))
    return tuple(result)


def _layout_tensors(state):
    result = []
    for name in ("thd_layout", "compressed_layout"):
        layout = getattr(state, name)
        if layout is not None:
            for field in fields(layout):
                value = getattr(layout, field.name)
                if isinstance(value, torch.Tensor):
                    if value.dtype not in _METADATA_DTYPES:
                        raise RuntimeError(
                            "CSA2 selection cache requires integer/boolean layout metadata"
                        )
                    result.append(((name, field.name, _geometry(value)), value))
    return tuple(result)


def _module_versions(module, *, allow_router_statistics=False):
    if module is None:
        return None
    statistics = set()
    if allow_router_statistics:
        from megatron.core.transformer.moe.router import TopKRouter

        for name, child in module.named_modules():
            if (
                isinstance(child, TopKRouter)
                and "local_tokens_per_expert" in child._non_persistent_buffers_set
            ):
                statistics.add(
                    f"{name}.local_tokens_per_expert" if name else "local_tokens_per_expert"
                )
    # Only the real router's nonpersistent token counter may change version:
    # an earlier microbatch's grad-enabled replay updates it for step-end bias
    # balancing. It does not feed selection. Identity, geometry and membership
    # remain guarded, as do every parameter and all other buffer versions.
    return (
        id(module),
        tuple(
            (
                kind,
                name,
                id(tensor),
                None if kind == "buffer" and name in statistics else tensor._version,
                _geometry(tensor),
            )
            for kind, tensors in (
                ("parameter", module.named_parameters()),
                ("buffer", module.named_buffers(remove_duplicate=not allow_router_statistics)),
            )
            for name, tensor in tensors
        ),
    )


def _group_version_difference(previous, current):
    """Describe the first mismatch using scalar metadata, never tensor contents."""
    if previous is None or len(previous) != len(current):
        return "checkpoint group membership changed"
    for index, (old, new) in enumerate(zip(previous, current)):
        prefix = f"group[{index}]"
        if old[0] != new[0]:
            return f"{prefix} module identity changed"
        old_items = {(item[0], item[1]): item for item in old[1]}
        new_items = {(item[0], item[1]): item for item in new[1]}
        for key in dict.fromkeys((*old_items, *new_items)):
            label = f"{prefix} {key[0]} {key[1][:160]}"
            if key not in old_items or key not in new_items:
                return f"{label}: membership changed"
            before, after = old_items[key], new_items[key]
            changes = []
            if before[2] != after[2]:
                changes.append("identity changed")
            if before[3] != after[3]:
                changes.append(f"version {before[3]} -> {after[3]}")
            if before[4] != after[4]:
                changes.append(f"geometry {before[4]} -> {after[4]}")
            if changes:
                return f"{label}: {', '.join(changes)}"[:512]
        if old != new:
            return f"{prefix} parameter/buffer enumeration changed"
    return "checkpoint group provenance changed"


def _rotary_provenance(module):
    if module is None:
        return None
    # RotaryEmbedding/YarnRotaryEmbedding also keep inv_freq* as ordinary tensor
    # attributes, rather than registered buffers. Include their scalar options.
    attributes = []
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if isinstance(value, torch.Tensor):
            attributes.append((name, id(value), value._version, _geometry(value)))
        elif value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device)):
            attributes.append((name, value))
    return _module_versions(module), tuple(attributes)


def _clone_candidates(candidates):
    if candidates is None:
        return None
    if candidates.indices.dtype != torch.int32 or candidates.lengths.dtype != torch.int32:
        raise RuntimeError("CSA2 selection cache requires integer candidate metadata")
    return CSA2CandidateBlocks(
        candidates.indices.detach().clone(),
        candidates.lengths.detach().clone(),
        candidates.block_size,
    )


def _equal_candidates(left, right):
    if left is None or right is None:
        return left is right
    return (
        left.block_size == right.block_size
        and torch.equal(left.indices, right.indices)
        and torch.equal(left.lengths, right.lengths)
    )


def _candidate_bytes(candidates):
    if candidates is None:
        return 0
    return sum(t.numel() * t.element_size() for t in (candidates.indices, candidates.lengths))


@dataclass
class _Selection:
    provenance: tuple
    indices: torch.Tensor
    candidates: CSA2CandidateBlocks | None
    candidate_input: CSA2CandidateBlocks | None
    layout_snapshot: tuple


class _SelectionPhase:
    def __init__(self, checkpoint, phase):
        self.checkpoint = checkpoint
        self.phase = phase

    def __enter__(self):
        self.checkpoint.enter(self.phase)

    def __exit__(self, exc_type, exc_value, traceback):
        self.checkpoint.exit(self.phase, exc_type is not None)


class SelectionCheckpoint:
    """Own one bounded cache and explicit forward/replay lifetime."""

    def __init__(self, mode: str, max_bytes: int, group_layers: tuple = ()):
        self.mode = mode
        self.max_bytes = max_bytes
        self.group_layers = group_layers
        self.group_versions = None
        self.entries = {}
        self.layout_snapshots = {}
        self.used_bytes = 0
        self.fallback = False
        self.phase = None
        self.finished = False
        self.forward_done = False
        self.seen = set()
        self.token = None

    def contexts(self) -> tuple[_SelectionPhase, _SelectionPhase]:
        """Return contexts consumed explicitly by the native checkpoint engine."""
        return _SelectionPhase(self, "forward"), _SelectionPhase(self, "replay")

    def enter(self, phase: str) -> None:
        """Reject nesting or repeated backward rather than reusing stale selections."""
        if self.finished:
            raise RuntimeError("CSA2 selection checkpoint has already completed or failed")
        if _ACTIVE_SELECTION.get() is not None:
            raise RuntimeError("Nested CSA2 selection checkpoints are unsupported")
        if phase == "replay" and not self.forward_done:
            raise RuntimeError("CSA2 selection replay is missing its initial forward")
        if phase == "replay":
            current_versions = tuple(
                _module_versions(layer, allow_router_statistics=True) for layer in self.group_layers
            )
            if self.group_versions != current_versions:
                difference = _group_version_difference(self.group_versions, current_versions)
                self.finished = True
                self.clear()
                raise RuntimeError(
                    "CSA2 selection replay checkpoint group parameter/buffer provenance mismatch: "
                    + difference
                )
        self.phase = phase
        self.seen.clear()
        self.token = _ACTIVE_SELECTION.set(self)

    def clear(self) -> None:
        """Drop all retained integer storage, including on exceptional exits."""
        self.entries.clear()
        self.layout_snapshots.clear()
        self.group_versions = None
        self.used_bytes = 0

    def exit(self, phase: str, failed: bool) -> None:
        """Validate complete consumption and always reset invocation-local visibility."""
        try:
            if not failed and phase == "forward":
                # Lazy buffers may materialize during forward. Capture the group
                # after execution, and reject changed QR projections, compressors
                # or other group parameters/buffers before any replay computation.
                self.group_versions = tuple(
                    _module_versions(layer, allow_router_statistics=True)
                    for layer in self.group_layers
                )
            if not failed and phase == "replay" and self.seen != self.entries.keys():
                raise RuntimeError("CSA2 selection replay did not consume every cached layer")
        finally:
            _ACTIVE_SELECTION.reset(self.token)
            self.token = None
            self.phase = None
            self.forward_done = phase == "forward" and not failed
            if failed or phase == "replay":
                self.finished = True
                self.clear()

    def select(
        self,
        module: Any,
        state: Any,
        x: torch.Tensor,
        qr: torch.Tensor,
        candidates: CSA2CandidateBlocks | None,
        compute: Callable,
        *,
        cp_group: Any = None,
    ) -> tuple[torch.Tensor, Any, CSA2CandidateBlocks | None]:
        """Reuse only discrete selection; callers retain all shared-K and attention work."""
        if self.fallback:
            return compute()
        key = (module, module.layer_idx)
        provenance = (_selection_provenance(module, state, x, qr, candidates), id(cp_group))
        layouts = _layout_tensors(state)
        if self.phase == "forward":
            if key in self.entries:
                raise RuntimeError("CSA2 selection layer was invoked twice in one checkpoint group")
            indices, scores, exported = compute()
            if scores is not None:
                raise RuntimeError("CSA2 selection cache must not retain differentiable scores")
            if indices.dtype not in (torch.int32, torch.int64):
                raise RuntimeError("CSA2 selection cache requires integer global indices")
            size = indices.numel() * indices.element_size()
            size += _candidate_bytes(exported) + _candidate_bytes(candidates)
            layout_snapshot, new_layouts = [], {}
            for layout_key, value in layouts:
                snapshot = next(
                    (
                        cached
                        for cached in self.layout_snapshots.get(layout_key, ())
                        if torch.equal(cached, value)
                    ),
                    None,
                )
                if snapshot is None:
                    new_layouts[layout_key] = value
                    size += value.numel() * value.element_size()
                layout_snapshot.append((layout_key, snapshot))
            if self.used_bytes + size > self.max_bytes:
                # Whole-group fallback: never truncate Top-K or retain a partial cache.
                self.fallback = True
                self.clear()
            else:
                clones = {
                    layout_key: value.detach().clone() for layout_key, value in new_layouts.items()
                }
                for layout_key, snapshot in clones.items():
                    self.layout_snapshots.setdefault(layout_key, []).append(snapshot)
                self.entries[key] = _Selection(
                    provenance,
                    indices.detach().clone(),
                    _clone_candidates(exported),
                    _clone_candidates(candidates),
                    tuple(
                        (layout_key, clones[layout_key] if snapshot is None else snapshot)
                        for layout_key, snapshot in layout_snapshot
                    ),
                )
                self.used_bytes += size
            return indices, scores, exported
        if self.phase != "replay" or key not in self.entries or key in self.seen:
            raise RuntimeError("CSA2 selection replay is missing a unique cached layer")
        entry = self.entries[key]
        if (
            entry.provenance != provenance
            or not _equal_candidates(entry.candidate_input, candidates)
            or len(entry.layout_snapshot) != len(layouts)
            or any(
                cached_key != layout_key or not torch.equal(snapshot, value)
                for (cached_key, snapshot), (layout_key, value) in zip(
                    entry.layout_snapshot, layouts
                )
            )
        ):
            raise RuntimeError(
                "CSA2 selection replay provenance or candidate/layout metadata mismatch"
            )
        self.seen.add(key)
        if self.mode == "observe":
            result = compute()
            if not torch.equal(entry.indices, result[0]) or not _equal_candidates(
                entry.candidates, result[2]
            ):
                raise RuntimeError("CSA2 observed selection differs from its initial forward")
            return result
        # Fresh clones protect the cache from consumer-side in-place metadata edits.
        return entry.indices.clone(), None, _clone_candidates(entry.candidates)


def _selection_provenance(module, state, x, qr, candidates):
    config = module.config
    config_values = []
    for name, value in vars(config).items():
        if name.startswith(("csa", "dsa")):
            config_values.append((name, tuple(value) if isinstance(value, list) else value))
    return (
        _SCHEMA_VERSION,
        module.layer_idx,
        module.kv_source_layer,
        module.index_source_layer,
        module.is_candidate_source,
        module.uses_candidates,
        module.compress_ratio,
        state.kv_source_layer,
        state.candidate_source_layer,
        _geometry(x),
        _geometry(qr),
        _geometry(state.indexer_k),
        _geometry(state.indexer_k_flat),
        _geometry(state.global_kv),
        _geometry(state.global_kv_flat),
        _layout_provenance(state.thd_layout),
        _layout_provenance(state.compressed_layout),
        tuple(config_values),
        getattr(config, "cp_partition_mode", None),
        tuple(
            (name, getattr(module.indexer, name, None))
            for name in ("topk", "n_heads", "head_dim", "precision")
        ),
        _module_versions(getattr(module, "compressor", None)),
        _rotary_provenance(getattr(module, "rotary_pos_emb", None)),
        module.use_fused_kernels,
        module.indexer.use_fused_kernels,
        os.getenv("MCORE_CSA2_INDEXER_FUSION", "0"),
        os.getenv("MCORE_CSA2_INDEXER_SORT_ROWS"),
        os.getenv("MCORE_CSA2_CANDIDATE_SCORING", "0"),
        _module_versions(module.indexer),
        (
            None
            if candidates is None
            else (
                candidates.block_size,
                _geometry(candidates.indices),
                _geometry(candidates.lengths),
                candidates.indices._version,
                candidates.lengths._version,
            )
        ),
    )


def _eligible(config):
    coefficient = config.dsa_indexer_loss_coeff
    return (
        type(coefficient) in (int, float)
        and getattr(config, "experimental_attention_variant", None) == "dsv4_hybrid"
        and math.isfinite(coefficient)
        and coefficient == 0
        and config.dsa_kernel_backend == "none"
        and config.dsa_indexer_precision == "bf16"
        and not (config.fp8 or config.fp4 or config.quant_recipe is not None)
        and not getattr(config, "distribute_saved_activations", False)
        and not getattr(config, "fine_grained_activation_offloading", False)
        and not getattr(config, "enable_cuda_graph", False)
        and getattr(config, "cuda_graph_impl", "none") in (None, "none")
        and not torch.compiler.is_compiling()
    )


def selection_checkpoint_context_fn(config: Any, *, group_layers: Any = ()) -> Callable | None:
    """Create a native full-checkpoint factory; selective/TE callers must not use it.

    The full-checkpoint caller supplies the group's layers to guard all parameter
    and buffer versions, including upstream QR projections and KV compressors.
    Shared KV from earlier groups is already a native saved-tensor boundary.
    No layer traversal occurs for the default-off or ineligible paths.
    """
    mode = os.getenv("MCORE_CSA2_RECOMPUTE_SELECTION", "off")
    if mode not in ("off", "observe", "replay"):
        raise ValueError("MCORE_CSA2_RECOMPUTE_SELECTION must be off, observe, or replay")
    if mode == "off" or not _eligible(config):
        return None
    from megatron.core.tensor_parallel.random import is_checkpointing
    from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

    if is_graph_capturing() or is_graph_warmup():
        return None
    if is_checkpointing() or _ACTIVE_SELECTION.get() is not None:
        raise RuntimeError("Nested CSA2 selection checkpoints are unsupported")
    max_bytes = int(os.getenv("MCORE_CSA2_RECOMPUTE_SELECTION_MAX_BYTES", str(256 * 1024 * 1024)))
    if max_bytes < 0:
        raise ValueError("MCORE_CSA2_RECOMPUTE_SELECTION_MAX_BYTES must be nonnegative")
    return SelectionCheckpoint(mode, max_bytes, tuple(group_layers)).contexts


def selection_checkpoint() -> SelectionCheckpoint | None:
    """Return the cache only during its explicitly scoped checkpoint execution."""
    return _ACTIVE_SELECTION.get()
