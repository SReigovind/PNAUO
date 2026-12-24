#!/usr/bin/env python3
"""
src/loss_mask.py

Source-aware classification-loss weighting for PNAUO.

Ownership contract for unified two-class runs:
  class 0 = person, class 1 = vehicle
  PP22 -> [1.0, alpha]
  UAD  -> [alpha, 1.0]
  unknown source -> [1.0, 1.0]

The wrapper is installed on the Ultralytics model's `criterion`, because
BaseModel.loss() calls self.criterion(preds, batch). Assigning only
trainer.criterion does not intercept that call.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_SOURCE_OWNERSHIP: Dict[str, Tuple[str, ...]] = {
    "pp22": ("person",),
    "uad": ("vehicle",),
}

_PERSON_NAMES = {"person", "people", "pedestrian", "human", "walker"}
_VEHICLE_NAMES = {
    "vehicle", "vehicles", "car", "cars", "truck", "bus", "bike", "motorcycle"
}


def _normalize_source_name(source: str) -> str:
    value = source.strip().lower()
    if any(token in value for token in ("personpath22", "pp22", "motde")):
        return "pp22"
    if any(token in value for token in ("ua-detrac", "ua_detrac", "uadetrac", "uad")):
        return "uad"
    return value


def _infer_source_from_path(im_path: str) -> Optional[str]:
    normalized = im_path.replace("\\", "/")
    low = normalized.lower()

    if "personpath22" in low or re.search(
        r"(?:^|[/_\-])pp22(?:[/_\-.]|$)", low
    ):
        return "pp22"

    if (
        "ua-detrac" in low
        or "ua_detrac" in low
        or "uadetrac" in low
        or "uadspecialist" in low
        or re.search(r"(?:^|[/_\-])uad(?:[/_\-.]|$)", low)
    ):
        return "uad"

    stem = Path(normalized).name.lower()
    if stem.startswith("uid"):
        return "pp22"
    if stem.startswith("mvi"):
        return "uad"
    return None


class _BaseSourceAwareLossMasker:
    family_tag = "base"

    def __init__(
        self,
        router: Any,
        nc: int,
        alpha: float = 0.0,
        mode: str = "cls_weight",
        apply_dual_head: bool = True,
        apply_to_dual_head_branches: bool = True,
        enabled: bool = True,
        class_names: Optional[Sequence[str]] = None,
        source_ownership: Optional[Dict[str, Sequence[int]]] = None,
    ) -> None:
        self.router = router
        self.nc = int(nc)
        self.alpha = float(alpha)
        self.mode = str(mode)
        self.apply_dual_head = bool(apply_dual_head)
        self.apply_to_dual_head_branches = bool(apply_to_dual_head_branches)
        self.enabled = bool(enabled) and self.nc > 1
        self.class_names = (
            list(class_names) if class_names else self._extract_class_names(router)
        )
        self.source_ownership_override: Dict[str, Tuple[int, ...]] = {
            _normalize_source_name(k): tuple(
                sorted({int(c) for c in values if 0 <= int(c) < self.nc})
            )
            for k, values in (source_ownership or {}).items()
        }
        self._class_mask_cache: Dict[str, Tuple[int, ...]] = {}
        self._default_indices_by_source = self._build_default_source_indices()

        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")

    @staticmethod
    def _extract_class_names(router: Any) -> List[str]:
        for attr in ("class_names", "names", "classes"):
            value = getattr(router, attr, None)
            if isinstance(value, dict):
                try:
                    return [str(value[i]) for i in sorted(value, key=lambda x: int(x))]
                except (TypeError, ValueError, KeyError):
                    pass
            if isinstance(value, (list, tuple)) and value:
                return [str(item) for item in value]
        return []

    def _resolve_role_indices(self, roles: Tuple[str, ...]) -> Tuple[int, ...]:
        matched: List[int] = []
        for idx, name in enumerate(self.class_names[: self.nc]):
            low = name.strip().lower()
            if "person" in roles and low in _PERSON_NAMES:
                matched.append(idx)
            if "vehicle" in roles and low in _VEHICLE_NAMES:
                matched.append(idx)

        if matched:
            return tuple(sorted(set(matched)))

        # PNAUO's documented unified class ordering.
        if self.nc == 2:
            if "person" in roles:
                return (0,)
            if "vehicle" in roles:
                return (1,)
        return tuple(range(self.nc))

    def _build_default_source_indices(self) -> Dict[str, Tuple[int, ...]]:
        result = {
            source: self._resolve_role_indices(roles)
            for source, roles in DEFAULT_SOURCE_OWNERSHIP.items()
        }
        result.update(
            {source: indices for source, indices in self.source_ownership_override.items()
             if indices}
        )
        return result

    def _get_source_classes_for_path(self, im_path: Any) -> Optional[Tuple[int, ...]]:
        key = str(im_path)
        if key in self._class_mask_cache:
            return self._class_mask_cache[key]

        source_name = _infer_source_from_path(key)
        if source_name in self._default_indices_by_source:
            owned = self._default_indices_by_source[source_name]
            self._class_mask_cache[key] = owned
            return owned

        # Prefer explicit router APIs, if present.
        owned_raw: Optional[Iterable[int]] = None
        for method_name in ("get_source_classes", "classes_for_path", "route_classes"):
            fn = getattr(self.router, method_name, None)
            if callable(fn):
                try:
                    owned_raw = fn(key)
                except Exception:
                    owned_raw = None
                if owned_raw is not None:
                    break

        # ManifestRouter.route() returns RoutingResult with annotated_classes.
        if owned_raw is None:
            route_fn = getattr(self.router, "route", None)
            if callable(route_fn):
                try:
                    info = route_fn(key)
                    if isinstance(info, dict):
                        owned_raw = (
                            info.get("classes")
                            or info.get("source_classes")
                            or info.get("annotated_classes")
                        )
                        raw_source = info.get("source") or info.get("dataset")
                    else:
                        owned_raw = (
                            getattr(info, "annotated_classes", None)
                            or getattr(info, "classes", None)
                        )
                        raw_source = (
                            getattr(info, "source", None)
                            or getattr(info, "dataset", None)
                        )
                    if raw_source:
                        source_name = _normalize_source_name(str(raw_source))
                except Exception:
                    owned_raw = None

        if owned_raw is not None:
            cleaned = tuple(
                sorted({int(c) for c in owned_raw if 0 <= int(c) < self.nc})
            )
            if cleaned:
                self._class_mask_cache[key] = cleaned
                return cleaned

        if source_name in self._default_indices_by_source:
            fallback = self._default_indices_by_source[source_name]
            self._class_mask_cache[key] = fallback
            return fallback

        return None

    def build_weight_matrix(
        self,
        im_files: Sequence[Any],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return a [batch, classes] matrix of per-image class weights."""
        batch_size = len(im_files)
        weights = torch.ones((batch_size, self.nc), device=device, dtype=dtype)

        if not self.enabled or self.alpha >= 1.0 or batch_size == 0:
            return weights

        for row, image_path in enumerate(im_files):
            owned = self._get_source_classes_for_path(image_path)
            if owned is None:
                # Unknown source is deliberately unmasked.
                continue
            weights[row, :] = self.alpha
            if owned:
                weights[row, list(owned)] = 1.0

        return weights

    def find_bce_targets(self, criterion: Any) -> List[Tuple[Any, str]]:
        raise NotImplementedError

    def wrap_criterion(self, criterion: Any) -> Any:
        if not self.enabled or criterion is None:
            return criterion
        if isinstance(criterion, _MaskedCriterionWrapper):
            return criterion
        return _MaskedCriterionWrapper(criterion, self)


class YOLO11LossMasker(_BaseSourceAwareLossMasker):
    """YOLO11 v8DetectionLoss: wraps criterion.bce."""

    family_tag = "yolo11"

    def find_bce_targets(self, criterion: Any) -> List[Tuple[Any, str]]:
        if (
            criterion is not None
            and isinstance(getattr(criterion, "bce", None), nn.Module)
        ):
            return [(criterion, "bce")]
        return []


class YOLO26LossMasker(_BaseSourceAwareLossMasker):
    """YOLO26 E2ELoss: wraps the BCE modules in its one2many/one2one branches."""

    family_tag = "yolo26"

    def find_bce_targets(self, criterion: Any) -> List[Tuple[Any, str]]:
        targets: List[Tuple[Any, str]] = []
        if criterion is None:
            return targets

        # Keep support for versions exposing a top-level BCE.
        if isinstance(getattr(criterion, "bce", None), nn.Module):
            targets.append((criterion, "bce"))

        if self.apply_dual_head and self.apply_to_dual_head_branches:
            for branch_name in ("one2many", "one2one"):
                branch = getattr(criterion, branch_name, None)
                if isinstance(getattr(branch, "bce", None), nn.Module):
                    targets.append((branch, "bce"))
        return targets


SourceAwareLossMasker = YOLO11LossMasker


def build_loss_masker_for_model(
    model_family: str,
    router: Any,
    nc: int,
    alpha: float,
    mode: str,
    apply_dual_head: bool,
    apply_to_dual_head_branches: bool,
    enabled: bool,
    class_names: Optional[Sequence[str]] = None,
) -> _BaseSourceAwareLossMasker:
    family = (model_family or "").strip().lower()
    masker_cls = YOLO26LossMasker if "26" in family else YOLO11LossMasker
    return masker_cls(
        router=router,
        nc=nc,
        alpha=alpha,
        mode=mode,
        apply_dual_head=apply_dual_head,
        apply_to_dual_head_branches=apply_to_dual_head_branches,
        enabled=enabled,
        class_names=class_names,
    )


class _WeightedBCEProxy(nn.Module):
    """Temporarily replaces an Ultralytics BCE module for one criterion call."""

    def __init__(
        self,
        base_bce: nn.Module,
        weight_matrix: torch.Tensor,
        batch_idx: Optional[torch.Tensor],
        nc: int,
        mode: str,
        stats: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.base_bce = base_bce
        self.weight_matrix = weight_matrix
        self.batch_idx = batch_idx
        self.nc = int(nc)
        self.mode = mode
        self.stats = stats

    def _resolve_weights_for_tensor(
        self, scores: torch.Tensor
    ) -> Optional[torch.Tensor]:
        batch_size, nc = self.weight_matrix.shape
        if batch_size == 0 or nc == 0:
            return None

        weights = self.weight_matrix.to(device=scores.device, dtype=scores.dtype)

        # Standard Ultralytics detection classification layout: [B, anchors, nc].
        if scores.ndim >= 3 and scores.shape[0] == batch_size:
            if scores.shape[-1] == nc:
                shape = (batch_size,) + (1,) * (scores.ndim - 2) + (nc,)
                return weights.view(shape)
            if scores.shape[1] == nc:
                shape = (batch_size, nc) + (1,) * (scores.ndim - 2)
                return weights.view(shape)

        # Simple [B, nc] layout.
        if scores.ndim == 2 and scores.shape[-1] == nc:
            if scores.shape[0] == batch_size:
                return weights
            if self.batch_idx is not None and self.batch_idx.numel() == scores.shape[0]:
                indices = self.batch_idx.to(
                    device=scores.device, dtype=torch.long
                ).clamp(0, batch_size - 1)
                return weights[indices]
            # A flattened prediction tensor has lost its image-to-row mapping.
            # Do not silently apply a wrong per-image mask.
            return None

        return None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        expanded = self._resolve_weights_for_tensor(pred)
        if expanded is None:
            self.stats["unmatched_bce_shapes"] += 1
            shape = (tuple(pred.shape), tuple(target.shape))
            if shape not in self.stats["unmatched_shapes"]:
                self.stats["unmatched_shapes"].append(shape)
            raise RuntimeError(
                "PNAUO loss mask could not align per-image class weights with "
                f"BCE tensors: pred={tuple(pred.shape)}, "
                f"target={tuple(target.shape)}, "
                f"weight_matrix={tuple(self.weight_matrix.shape)}. "
                "Refusing to silently run an unmasked BCE."
            )

        if tuple(pred.shape) != tuple(target.shape):
            raise RuntimeError(
                f"BCE pred/target shape mismatch: {tuple(pred.shape)} vs "
                f"{tuple(target.shape)}"
            )

        reduction = getattr(self.base_bce, "reduction", "mean")
        pos_weight = getattr(self.base_bce, "pos_weight", None)

        if isinstance(self.base_bce, nn.BCEWithLogitsLoss):
            per_element = F.binary_cross_entropy_with_logits(
                pred,
                target,
                pos_weight=pos_weight,
                reduction="none",
            )
        else:
            had_reduction = hasattr(self.base_bce, "reduction")
            if had_reduction:
                self.base_bce.reduction = "none"
            try:
                per_element = self.base_bce(pred, target)
            finally:
                if had_reduction:
                    self.base_bce.reduction = reduction

        weighted = per_element * expanded
        self.stats["applied_calls"] += 1
        self.stats["masked_elements"] += int(expanded.numel())

        if reduction == "none":
            return weighted
        if reduction == "sum":
            return weighted.sum()
        if self.mode == "cls_weight_target_norm":
            return weighted.sum() / target.sum().clamp_min(1.0)
        return weighted.mean()


class _MaskedCriterionWrapper(nn.Module):
    """Wraps a criterion call and applies source weights to its BCE modules."""

    def __init__(
        self, base_criterion: Any, masker: _BaseSourceAwareLossMasker
    ) -> None:
        super().__init__()
        self.base_criterion = base_criterion
        self.masker = masker
        self.forward_calls = 0
        self.last_call_stats: Dict[str, Any] = {}
        self.last_mask_stats: Dict[str, Any] = {
            "masker": masker.family_tag,
            "wrapped_bce_count": len(masker.find_bce_targets(base_criterion)),
            "criterion_forward_calls": 0,
            "epoch_applied_calls": 0,
            "epoch_masked_elements": 0,
            "total_applied_calls": 0,
            "total_masked_elements": 0,
            "skipped_no_im_file": 0,
            "unmatched_bce_shapes": 0,
            "unmatched_shapes": [],
        }

    def __getattr__(self, name: str) -> Any:
        if name in {
            "base_criterion", "masker", "forward_calls",
            "last_call_stats", "last_mask_stats"
        }:
            return super().__getattr__(name)
        return getattr(self.base_criterion, name)

    def reset_epoch_stats(self) -> None:
        self.last_mask_stats["wrapped_bce_count"] = len(
            self.masker.find_bce_targets(self.base_criterion)
        )
        self.last_mask_stats["criterion_forward_calls"] = 0
        self.last_mask_stats["epoch_applied_calls"] = 0
        self.last_mask_stats["epoch_masked_elements"] = 0
        self.last_mask_stats["unmatched_bce_shapes"] = 0
        self.last_mask_stats["unmatched_shapes"] = []

    def consume_epoch_mask_stats(self) -> Dict[str, Any]:
        snapshot = dict(self.last_mask_stats)
        snapshot["unmatched_shapes"] = list(self.last_mask_stats["unmatched_shapes"])
        self.reset_epoch_stats()
        return snapshot

    @contextlib.contextmanager
    def _masked_bce_context(
        self,
        weight_matrix: torch.Tensor,
        batch_idx: Optional[torch.Tensor],
    ) -> Iterator[None]:
        targets = self.masker.find_bce_targets(self.base_criterion)
        if not targets:
            raise RuntimeError(
                f"{self.masker.family_tag} criterion has no supported BCE module."
            )

        proxy_stats: Dict[str, Any] = {
            "applied_calls": 0,
            "masked_elements": 0,
            "unmatched_bce_shapes": 0,
            "unmatched_shapes": [],
        }
        saved: List[Tuple[Any, str, Any]] = []

        previous_weights = getattr(
            self.base_criterion, "_pnauo_cls_weights", None
        )
        setattr(self.base_criterion, "_pnauo_cls_weights", weight_matrix)

        try:
            for owner, attribute in targets:
                original = getattr(owner, attribute)
                proxy = _WeightedBCEProxy(
                    base_bce=original,
                    weight_matrix=weight_matrix,
                    batch_idx=batch_idx,
                    nc=self.masker.nc,
                    mode=self.masker.mode,
                    stats=proxy_stats,
                )
                saved.append((owner, attribute, original))
                setattr(owner, attribute, proxy)

            yield
        finally:
            for owner, attribute, original in reversed(saved):
                setattr(owner, attribute, original)

            if previous_weights is None:
                if hasattr(self.base_criterion, "_pnauo_cls_weights"):
                    delattr(self.base_criterion, "_pnauo_cls_weights")
            else:
                setattr(
                    self.base_criterion, "_pnauo_cls_weights", previous_weights
                )

            applied = int(proxy_stats["applied_calls"])
            elements = int(proxy_stats["masked_elements"])
            self.last_call_stats = {
                "masker": self.masker.family_tag,
                "wrapped_bce_count": len(saved),
                **proxy_stats,
            }
            self.last_mask_stats["epoch_applied_calls"] += applied
            self.last_mask_stats["epoch_masked_elements"] += elements
            self.last_mask_stats["total_applied_calls"] += applied
            self.last_mask_stats["total_masked_elements"] += elements
            self.last_mask_stats["unmatched_bce_shapes"] += int(
                proxy_stats["unmatched_bce_shapes"]
            )
            for shape in proxy_stats["unmatched_shapes"]:
                if shape not in self.last_mask_stats["unmatched_shapes"]:
                    self.last_mask_stats["unmatched_shapes"].append(shape)

    def forward(self, preds: Any, batch: Dict[str, Any]) -> Any:
        self.forward_calls += 1
        self.last_mask_stats["criterion_forward_calls"] += 1

        im_files = batch.get("im_file") if isinstance(batch, dict) else None
        if not self.masker.enabled:
            return self.base_criterion(preds, batch)
        if not isinstance(im_files, (list, tuple)) or len(im_files) == 0:
            self.last_mask_stats["skipped_no_im_file"] += 1
            raise RuntimeError(
                "PNAUO loss masking is enabled, but batch['im_file'] is missing "
                "or empty. Cannot determine per-image source ownership."
            )

        reference = batch.get("img") if isinstance(batch, dict) else None
        if isinstance(reference, torch.Tensor):
            device = reference.device
        else:
            device = torch.device("cpu")

        weights = self.masker.build_weight_matrix(
            im_files, device=device, dtype=torch.float32
        )

        batch_idx = (
            batch.get("batch_idx")
            if isinstance(batch, dict)
            and isinstance(batch.get("batch_idx"), torch.Tensor)
            else None
        )

        with self._masked_bce_context(weights, batch_idx):
            return self.base_criterion(preds, batch)


def build_loss_masking_callback(
    masker: _BaseSourceAwareLossMasker,
) -> Callable[[Any], None]:
    """Install the wrapper on the model criterion used by Ultralytics loss()."""

    def _on_train_start(trainer: Any) -> None:
        if not masker.enabled:
            print(
                "[loss_mask] Masking disabled; leaving Ultralytics criterion untouched."
            )
            return

        trainer_model = getattr(trainer, "model", None)
        if trainer_model is None:
            raise RuntimeError(
                "[loss_mask] trainer.model is unavailable at on_train_start."
            )

        # Be safe if the trainer exposes a DDP-wrapped model.
        model = getattr(trainer_model, "module", trainer_model)
        if not callable(getattr(model, "init_criterion", None)):
            raise RuntimeError(
                "[loss_mask] trainer.model has no callable init_criterion()."
            )

        # This is the criterion actually called by Ultralytics BaseModel.loss().
        criterion = getattr(model, "criterion", None)
        if criterion is None:
            criterion = model.init_criterion()
            model.criterion = criterion

        if isinstance(criterion, _MaskedCriterionWrapper):
            wrapped = criterion
        else:
            wrapped = masker.wrap_criterion(criterion)

        bce_targets = masker.find_bce_targets(
            getattr(wrapped, "base_criterion", wrapped)
        )
        if not bce_targets:
            raise RuntimeError(
                f"[loss_mask] No supported BCE modules found for "
                f"{masker.family_tag}; refusing to start an unmasked run."
            )

        # Critical assignment: model.loss() calls model.criterion(...).
        model.criterion = wrapped

        # Keep this reference for existing PNAUO epoch diagnostics.
        trainer.criterion = wrapped

        print(
            f"[loss_mask] Installed on model.criterion "
            f"(masker={masker.family_tag}, mode={masker.mode}, "
            f"alpha={masker.alpha}, nc={masker.nc}, "
            f"dual_head={masker.apply_dual_head}, "
            f"bce_targets={len(bce_targets)}, "
            f"model_criterion_id={id(model.criterion)})"
        )

    return _on_train_start
