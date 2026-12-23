#!/usr/bin/env python3
"""
src/loss_mask.py

Source-aware classification loss masking for PNAUO training.
Stateless with respect to resume/disk state so it works identically for:
- Real runs (with ResumeManager under runs/<model>/<run>/)
- Isolated smoke runs (--smoke under runs/_smoke/<model>/<run>_<UTC>/)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class SourceAwareLossMasker:
    """Applies per-image, per-class weights based on ManifestRouter ownership."""

    def __init__(
        self,
        router: Any,
        nc: int,
        alpha: float = 0.0,
        mode: str = "cls_weight",
        apply_dual_head: bool = True,
        apply_to_dual_head_branches: bool = True,
        enabled: bool = True,
    ) -> None:
        self.router = router
        self.nc = int(nc)
        self.alpha = float(alpha)
        self.mode = str(mode)
        self.apply_dual_head = bool(apply_dual_head)
        self.apply_to_dual_head_branches = bool(apply_to_dual_head_branches)
        self.enabled = bool(enabled)
        self._class_mask_cache: Dict[str, Tuple[int, ...]] = {}

    def _get_source_classes_for_path(self, im_path: Any) -> Optional[Tuple[int, ...]]:
        key = str(im_path)
        if key in self._class_mask_cache:
            return self._class_mask_cache[key]

        owned: Optional[Iterable[int]] = None
        for method_name in ("get_source_classes", "classes_for_path", "route_classes"):
            fn = getattr(self.router, method_name, None)
            if callable(fn):
                try:
                    owned = fn(key)
                    break
                except Exception:
                    owned = None

        if owned is None:
            fn = getattr(self.router, "route", None)
            if callable(fn):
                try:
                    info = fn(key)
                    if isinstance(info, dict):
                        owned = info.get("classes") or info.get("source_classes")
                    elif hasattr(info, "classes"):
                        owned = getattr(info, "classes")
                except Exception:
                    owned = None

        if owned is None:
            return None

        cleaned = tuple(sorted({int(c) for c in owned if 0 <= int(c) < self.nc}))
        self._class_mask_cache[key] = cleaned
        return cleaned

    def build_weight_matrix(
        self,
        im_files: Sequence[Any],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        batch_size = len(im_files)
        if not self.enabled or self.alpha >= 1.0 or batch_size == 0:
            return torch.ones((batch_size, self.nc), device=device, dtype=dtype)

        weights = torch.full(
            (batch_size, self.nc),
            fill_value=self.alpha,
            device=device,
            dtype=dtype,
        )
        for i, im_path in enumerate(im_files):
            owned = self._get_source_classes_for_path(im_path)
            if owned is None:
                weights[i, :] = 1.0
            else:
                for cls_idx in owned:
                    weights[i, cls_idx] = 1.0
        return weights

    def wrap_criterion(self, criterion: Any) -> Any:
        if not self.enabled or criterion is None:
            return criterion
        if isinstance(criterion, _MaskedCriterionWrapper):
            return criterion
        return _MaskedCriterionWrapper(base_criterion=criterion, masker=self)


class _MaskedCriterionWrapper(nn.Module):
    def __init__(self, base_criterion: Any, masker: SourceAwareLossMasker) -> None:
        super().__init__()
        self.base_criterion = base_criterion
        self.masker = masker

    def __getattr__(self, name: str) -> Any:
        if name in ("base_criterion", "masker"):
            return super().__getattr__(name)
        return getattr(self.base_criterion, name)

    def _run_with_mask(self, weight_matrix: torch.Tensor, fn: Callable[[], Any]) -> Any:
        prev_mask = getattr(self.base_criterion, "_pnauo_cls_weights", None)
        setattr(self.base_criterion, "_pnauo_cls_weights", weight_matrix)
        try:
            return fn()
        finally:
            if prev_mask is None:
                if hasattr(self.base_criterion, "_pnauo_cls_weights"):
                    delattr(self.base_criterion, "_pnauo_cls_weights")
            else:
                setattr(self.base_criterion, "_pnauo_cls_weights", prev_mask)

    def forward(self, preds: Any, batch: Dict[str, Any]) -> Any:
        im_files: Optional[List[Any]] = batch.get("im_file") if isinstance(batch, dict) else None
        if not self.masker.enabled or not im_files:
            return self.base_criterion(preds, batch)

        ref_tensor: Optional[torch.Tensor] = None
        if isinstance(batch, dict) and isinstance(batch.get("img"), torch.Tensor):
            ref_tensor = batch["img"]
        elif isinstance(preds, torch.Tensor):
            ref_tensor = preds
        elif isinstance(preds, (list, tuple)):
            for item in preds:
                if isinstance(item, torch.Tensor):
                    ref_tensor = item
                    break

        device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")
        weights = self.masker.build_weight_matrix(im_files, device=device, dtype=torch.float32)
        return self._run_with_mask(weights, lambda: self.base_criterion(preds, batch))


def build_loss_masking_callback(masker: SourceAwareLossMasker) -> Callable[[Any], None]:
    def _on_train_start(trainer: Any) -> None:
        if not masker.enabled:
            print("[loss_mask] Masking disabled; leaving Ultralytics criterion untouched.")
            return

        criterion = getattr(trainer, "criterion", None)
        if criterion is None:
            model = getattr(trainer, "model", None)
            if model is not None and hasattr(model, "init_criterion"):
                criterion = model.init_criterion()
                trainer.criterion = criterion

        if criterion is None:
            print("[loss_mask] WARNING: trainer.criterion not found; skipping wrap.")
            return

        trainer.criterion = masker.wrap_criterion(criterion)
        print(
            f"[loss_mask] Wrapped criterion (mode={masker.mode}, "
            f"alpha={masker.alpha}, nc={masker.nc}, "
            f"dual_head={masker.apply_dual_head})"
        )

    return _on_train_start