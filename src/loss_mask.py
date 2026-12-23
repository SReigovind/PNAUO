#!/usr/bin/env python3
"""
src/loss_mask.py

Source-aware classification loss masking for PNAUO.
Contracts:
  - No mutable global state; all parameters live inside SourceLossMasker.
  - Supports unified 2-class schema (0: person from PP22, 1: vehicle from UAD)
    and specialist 1-class runs (no masking needed).
  - Dual-head parity for YOLO26s: applies the exact same per-image source mask
    to both `one2many` and `one2one` classification loss tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.manifest_router import ManifestRouter, SOURCE_PP22, SOURCE_UAD


@dataclass(frozen=True)
class MaskStats:
    batch_size: int
    pp22_count: int
    uad_count: int
    unknown_count: int
    alpha: float


class SourceLossMasker:
    """Computes and applies per-image, per-class classification loss weights."""

    def __init__(
        self,
        router: ManifestRouter,
        nc: int,
        alpha: float = 1.0,
        mode: str = "source_aware_cls",
        source_classes: Optional[Dict[str, Sequence[int]]] = None,
        apply_dual_head: bool = True,
        dual_head_branches: Sequence[str] = ("one2many", "one2one"),
    ) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        self.router = router
        self.nc = int(nc)
        self.alpha = float(alpha)
        self.mode = str(mode)
        self.apply_dual_head = bool(apply_dual_head)
        self.dual_head_branches = tuple(dual_head_branches)

        if source_classes is not None:
            self.source_classes: Dict[str, Tuple[int, ...]] = {
                str(k).lower(): tuple(int(c) for c in v)
                for k, v in source_classes.items()
            }
        else:
            self.source_classes = dict(router.source_classes)

        self.last_stats = MaskStats(
            batch_size=0,
            pp22_count=0,
            uad_count=0,
            unknown_count=0,
            alpha=self.alpha,
        )

    @property
    def active(self) -> bool:
        return self.mode == "source_aware_cls" and self.nc >= 2

    def build_batch_class_weights(
        self,
        sample_ids: Sequence[str],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, MaskStats]:
        """
        Return tensor of shape [B, nc] containing per-image classification weights.
        For PP22 (annotated={0}): class 0 -> 1.0, class 1 -> alpha.
        For UAD  (annotated={1}): class 1 -> 1.0, class 0 -> alpha.
        """
        batch_size = len(sample_ids)
        weights = torch.ones((batch_size, self.nc), device=device, dtype=dtype)

        pp22_cnt = 0
        uad_cnt = 0
        unk_cnt = 0

        if not self.active or batch_size == 0:
            stats = MaskStats(
                batch_size=batch_size,
                pp22_count=0,
                uad_count=0,
                unknown_count=0,
                alpha=self.alpha,
            )
            self.last_stats = stats
            return weights, stats

        for idx, sid in enumerate(sample_ids):
            res = self.router.route(sid)
            if res.source == SOURCE_PP22:
                pp22_cnt += 1
            elif res.source == SOURCE_UAD:
                uad_cnt += 1
            else:
                unk_cnt += 1

            annotated = set(res.annotated_classes)
            for cls_id in range(self.nc):
                weights[idx, cls_id] = 1.0 if cls_id in annotated else self.alpha

        stats = MaskStats(
            batch_size=batch_size,
            pp22_count=pp22_cnt,
            uad_count=uad_cnt,
            unknown_count=unk_cnt,
            alpha=self.alpha,
        )
        self.last_stats = stats
        return weights, stats

    def _broadcast_weights(
        self,
        loss_cls: torch.Tensor,
        batch_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast [B, nc] weights onto [B, ...], [B, C, N], or scalar cls loss."""
        if loss_cls.ndim == 0:
            return loss_cls * batch_weights.mean()

        batch_size = batch_weights.shape[0]
        if loss_cls.shape[0] != batch_size:
            # Fallback if loss is already reduced across batch
            return loss_cls * batch_weights.mean()

        if loss_cls.ndim == 2 and loss_cls.shape[1] == self.nc:
            return loss_cls * batch_weights.to(device=loss_cls.device, dtype=loss_cls.dtype)

        if loss_cls.ndim >= 2 and loss_cls.shape[1] == self.nc:
            shape = [batch_size, self.nc] + [1] * (loss_cls.ndim - 2)
            return loss_cls * batch_weights.view(*shape).to(
                device=loss_cls.device, dtype=loss_cls.dtype
            )

        # Anchor/query-flattened loss fallback: mean per-image weight
        per_img = batch_weights.mean(dim=1)
        shape = [batch_size] + [1] * (loss_cls.ndim - 1)
        return loss_cls * per_img.view(*shape).to(
            device=loss_cls.device, dtype=loss_cls.dtype
        )

    def apply_to_cls_loss(
        self,
        loss_cls: torch.Tensor,
        sample_ids: Sequence[str],
    ) -> torch.Tensor:
        if not self.active:
            return loss_cls
        batch_weights, _ = self.build_batch_class_weights(
            sample_ids=sample_ids,
            device=loss_cls.device,
            dtype=loss_cls.dtype,
        )
        return self._broadcast_weights(loss_cls, batch_weights)

    def apply_dual_head_losses(
        self,
        branch_losses: Dict[str, Dict[str, torch.Tensor]],
        sample_ids: Sequence[str],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Apply the exact same per-image source mask to every configured branch
        (e.g. `one2many` and `one2one` for YOLO26s) so dual-head parity holds.
        """
        if not self.active:
            return branch_losses

        first_tensor: Optional[torch.Tensor] = None
        for branch_name in self.dual_head_branches:
            bdict = branch_losses.get(branch_name)
            if bdict and isinstance(bdict.get("cls"), torch.Tensor):
                first_tensor = bdict["cls"]
                break

        if first_tensor is None:
            return branch_losses

        batch_weights, _ = self.build_batch_class_weights(
            sample_ids=sample_ids,
            device=first_tensor.device,
            dtype=first_tensor.dtype,
        )

        branches_to_mask = (
            self.dual_head_branches if self.apply_dual_head else ("one2many",)
        )
        for branch_name in branches_to_mask:
            bdict = branch_losses.get(branch_name)
            if not bdict or not isinstance(bdict.get("cls"), torch.Tensor):
                continue
            cls_t = bdict["cls"]
            bdict["cls"] = self._broadcast_weights(cls_t, batch_weights)

        return branch_losses


def wrap_ultralytics_loss_cls(
    loss_fn: Any,
    masker: SourceLossMasker,
    sample_id_getter: Optional[Any] = None,
) -> Any:
    """
    Wrap an Ultralytics v8DetectionLoss / dual-head loss object so classification
    losses are masked per batch without mutating global state.
    """
    if not masker.active or getattr(loss_fn, "_pnauo_masked", False):
        return loss_fn

    orig_call = loss_fn.__call__

    def _masked_call(preds: Any, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        loss, loss_items = orig_call(preds, batch)
        sample_ids: List[str] = []
        if callable(sample_id_getter):
            sample_ids = list(sample_id_getter(batch))
        elif isinstance(batch, dict):
            for key in ("im_file", "img_path", "paths"):
                vals = batch.get(key)
                if isinstance(vals, (list, tuple)):
                    sample_ids = [str(v) for v in vals]
                    break

        if sample_ids and isinstance(loss_items, torch.Tensor) and loss_items.numel() >= 2:
            # Compute delta on cls component (index 1 in standard YOLO loss_items)
            orig_cls = loss_items[1].detach()
            scaled_cls = masker.apply_to_cls_loss(orig_cls, sample_ids)
            delta = scaled_cls - orig_cls
            loss = loss + delta
            loss_items = loss_items.clone()
            loss_items[1] = scaled_cls
        return loss, loss_items

    loss_fn.__call__ = _masked_call  # type: ignore[method-assign]
    loss_fn._pnauo_masked = True  # type: ignore[attr-defined]
    return loss_fn