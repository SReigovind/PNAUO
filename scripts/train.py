#!/usr/bin/env python3
"""
scripts/train.py

Run from the PNAUO/ project root to train a single PNAUO configuration.
- Real runs: ResumeManager under runs/<model>/<run>/
- Smoke runs (--smoke): isolated 1-epoch runs under runs/_smoke/<model>/<run>_<UTC>/
  with resume explicitly disabled.
- Architecture-aware loss masking:
  - yolo11s -> YOLO11LossMasker (v8DetectionLoss)
  - yolo26s -> YOLO26LossMasker (E2ELoss: one2many.bce, one2one.bce)
  - Specialist runs (expert_* or nc <= 1) -> masking disabled
- Wraps raw_model.criterion (where Ultralytics 8.4 DetectionModel.loss() executes)
  and keeps trainer.criterion synced.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RunConfig, load_run_config, resolve_dataset_yaml_to_cache
from src.loss_mask import (
    _BaseSourceAwareLossMasker,
    _MaskedCriterionWrapper,
    build_loss_masker_for_model,
    build_loss_masking_callback,
)
from src.manifest_router import ManifestRouter
from src.metrics_io import rebuild_epoch_history_csv, write_json
from src.resume_io import ResumeManager


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _apply_mig_lease(
    lease_path: Path,
    probe_if_missing: bool,
    min_free_gb: float,
) -> Optional[Dict[str, Any]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return {"source": "env", "uuid": os.environ["CUDA_VISIBLE_DEVICES"]}

    if lease_path.is_file():
        payload = json.loads(lease_path.read_text(encoding="utf-8"))
        uuid_val = payload.get("selected_uuid") or payload.get("uuid")
        if uuid_val:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(uuid_val)
            return {"source": "lease", "path": str(lease_path), "uuid": str(uuid_val)}

    if not probe_if_missing:
        raise RuntimeError(
            f"No MIG lease found at '{lease_path}' and CUDA_VISIBLE_DEVICES is unset. "
            "Launch via the TUI or pass --probe-if-missing."
        )

    from scripts.mig_session import select_best_mig_device

    sel = select_best_mig_device(min_free_gb=min_free_gb, set_env=True, quiet=False)
    return {"source": "fallback_probe", "uuid": sel.uuid, "free_gb": sel.free_gb}


def _extract_losses(trainer: Any) -> Dict[str, float]:
    losses: Dict[str, float] = {}
    loss_items = getattr(trainer, "label_loss_items", None)
    loss_tensor = getattr(trainer, "loss", None)
    if callable(loss_items) and loss_tensor is not None:
        try:
            items = loss_items(loss_tensor.detach())
            if isinstance(items, dict):
                for k, v in items.items():
                    losses[str(k)] = float(v)
        except Exception:
            pass
    if not losses and hasattr(trainer, "tloss") and trainer.tloss is not None:
        try:
            t = trainer.tloss.detach().cpu().tolist()
            for idx, name in enumerate(("box", "cls", "dfl")):
                if idx < len(t):
                    losses[name] = float(t[idx])
        except Exception:
            pass
    return losses


def _extract_metrics(trainer: Any) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    raw = getattr(trainer, "metrics", None)
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                metrics[str(k)] = float(v)
            except (TypeError, ValueError):
                pass
    return metrics


def _load_yaml_class_names(yaml_path: Path) -> Optional[List[str]]:
    if yaml is None or not yaml_path.is_file():
        return None
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        names = data.get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
        if isinstance(names, list):
            return [str(x) for x in names]
    except Exception:
        return None
    return None


def _unwrap_model(model: Any) -> Any:
    return getattr(model, "module", model) if model is not None else None


def _ensure_criterion_wrapped(
    trainer: Any,
    masker: _BaseSourceAwareLossMasker,
    stage: str,
    logged_ids: set[int],
) -> None:
    if not masker.enabled:
        return

    raw_model = _unwrap_model(getattr(trainer, "model", None))
    if raw_model is None:
        return

    crit = getattr(raw_model, "criterion", None)
    if crit is None:
        crit = getattr(trainer, "criterion", None)
    if crit is None and hasattr(raw_model, "init_criterion"):
        crit = raw_model.init_criterion()
        raw_model.criterion = crit

    if crit is None:
        return

    if not isinstance(crit, _MaskedCriterionWrapper):
        wrapped = masker.wrap_criterion(crit)
        raw_model.criterion = wrapped
        trainer.criterion = wrapped
        wid = id(wrapped)
        if wid not in logged_ids:
            logged_ids.add(wid)
            bce_targets = masker.find_bce_targets(getattr(wrapped, "base_criterion", wrapped))
            print(
                f"[loss_mask] Wrapped model.criterion at {stage} "
                f"(masker={masker.family_tag}, id={wid}, bce_targets={len(bce_targets)})"
            )
    else:
        if getattr(raw_model, "criterion", None) is not crit:
            raw_model.criterion = crit
        if getattr(trainer, "criterion", None) is not crit:
            trainer.criterion = crit


def _get_mask_stats(trainer: Any) -> Optional[Dict[str, Any]]:
    raw_model = _unwrap_model(getattr(trainer, "model", None))
    for obj in (raw_model, trainer):
        criterion = getattr(obj, "criterion", None) if obj is not None else None
        if isinstance(criterion, _MaskedCriterionWrapper):
            return criterion.consume_epoch_mask_stats()
    criterion = getattr(trainer, "criterion", None)
    return getattr(criterion, "last_mask_stats", None)


def run_training(cfg: RunConfig, args: argparse.Namespace) -> None:
    is_smoke = bool(args.smoke)
    is_specialist = cfg.run_name.startswith("expert_") or cfg.model.nc <= 1
    target_epochs = (
        1
        if is_smoke
        else (int(args.epochs) if args.epochs is not None else cfg.training.epochs)
    )

    if is_smoke:
        smoke_root = cfg.project_root / "runs" / "_smoke" / cfg.model.family
        run_dir = smoke_root / f"{cfg.run_name}_{_utc_stamp()}"
        run_dir.mkdir(parents=True, exist_ok=True)
        resume_mgr: Optional[ResumeManager] = None
        resume_from: Optional[Path] = None
        print(
            f"[train] SMOKE MODE: isolated dir={run_dir} "
            "(resume disabled, epochs=1, real run dir untouched)"
        )
    else:
        run_dir = cfg.run_dir
        resume_mgr = ResumeManager(run_dir=run_dir)
        plan = resume_mgr.prepare_resume(target_epochs=target_epochs)
        if len(plan.committed_epochs) >= target_epochs and not args.force:
            print(
                f"[train] {cfg.model.family}/{cfg.run_name} already has "
                f"{len(plan.committed_epochs)}/{target_epochs} committed epochs. Skipping."
            )
            return
        resume_from = plan.last_ckpt if plan.can_resume_weights else None

    mask_cfg = cfg.masking
    mask_enabled = False if is_specialist else bool(getattr(mask_cfg, "enabled", True))
    alpha_val = 1.0 if is_specialist else float(getattr(mask_cfg, "alpha", 1.0))

    resolved_yaml = resolve_dataset_yaml_to_cache(
        dataset_yaml=cfg.data.yaml_path,
        cache_dir=cfg.cache_dir,
        run_name=cfg.run_name,
        model_family=cfg.model.family,
        project_root=cfg.project_root,
        cache_tag=f"mask={int(mask_enabled)}:alpha={alpha_val}",
    )
    class_names = _load_yaml_class_names(resolved_yaml)

    router = ManifestRouter(
        data_root=cfg.data_root,
        source_classes=cfg.data.source_classes or None,
        routing_priority=cfg.routing_priority,
        strict=cfg.strict_routing,
    )

    masker = build_loss_masker_for_model(
        model_family=cfg.model.family,
        router=router,
        nc=cfg.model.nc,
        alpha=alpha_val,
        mode=str(getattr(mask_cfg, "mode", "cls_weight")),
        apply_dual_head=bool(getattr(mask_cfg, "apply_dual_head", True)),
        apply_to_dual_head_branches=bool(
            getattr(
                mask_cfg,
                "apply_to_dual_head_branches",
                getattr(cfg, "apply_to_dual_head_branches", True),
            )
        ),
        enabled=mask_enabled,
        class_names=class_names,
    )

    from ultralytics import YOLO  # type: ignore

    model_source = (
        str(resume_from) if (not is_smoke and resume_from is not None) else cfg.model.weights
    )
    model = YOLO(model_source)

    epochs_dir = run_dir / "epochs"
    epochs_dir.mkdir(parents=True, exist_ok=True)
    epoch_records: List[Dict[str, Any]] = []
    logged_wrapper_ids: set[int] = set()

    def _on_train_start_sync(trainer: Any) -> None:
        build_loss_masking_callback(masker)(trainer)
        _ensure_criterion_wrapped(trainer, masker, "on_train_start", logged_wrapper_ids)

    def _on_fit_epoch_start(trainer: Any) -> None:
        _ensure_criterion_wrapped(trainer, masker, "on_fit_epoch_start", logged_wrapper_ids)

    def _on_train_batch_start(trainer: Any) -> None:
        _ensure_criterion_wrapped(trainer, masker, "on_train_batch_start", logged_wrapper_ids)

    def _on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        losses = _extract_losses(trainer)
        metrics = _extract_metrics(trainer)
        raw_model = _unwrap_model(getattr(trainer, "model", None))
        model_crit = getattr(raw_model, "criterion", None) if raw_model is not None else None
        trainer_crit = getattr(trainer, "criterion", None)
        crit = model_crit if isinstance(model_crit, _MaskedCriterionWrapper) else trainer_crit
        is_wrapper = isinstance(crit, _MaskedCriterionWrapper)
        mask_stats = _get_mask_stats(trainer)

        if is_specialist:
            assert not isinstance(model_crit, _MaskedCriterionWrapper) and not isinstance(
                trainer_crit, _MaskedCriterionWrapper
            ), "Specialist run must not wrap criterion with _MaskedCriterionWrapper."

        if mask_stats is not None:
            print(
                f"[loss_mask] epoch={epoch_num} is_wrapper={is_wrapper} "
                f"id={id(crit)} last_mask_stats={mask_stats}"
            )

        payload: Dict[str, Any] = {
            "epoch": epoch_num,
            "committed_utc": datetime.now(timezone.utc).isoformat(),
            "smoke": is_smoke,
            "losses": losses,
            "metrics": metrics,
        }
        if mask_stats is not None:
            payload["mask_stats"] = mask_stats

        write_json(epochs_dir / f"epoch_{epoch_num:03d}.json", payload)
        epoch_records.append(payload)
        rebuild_epoch_history_csv(epoch_records, run_dir / "epoch_history.csv")

        if resume_mgr is not None:
            save_dir = Path(getattr(trainer, "save_dir", run_dir / "ultralytics"))
            weights_dir = save_dir / "weights"
            last_pt = weights_dir / "last.pt"
            best_pt = weights_dir / "best.pt"
            resume_mgr.commit_epoch(
                epoch=epoch_num,
                metrics=metrics,
                losses=losses,
                last_checkpoint_src=last_pt if last_pt.is_file() else None,
                best_checkpoint_src=best_pt if best_pt.is_file() else None,
                extra={"save_dir": str(save_dir)},
            )

    model.add_callback("on_train_start", _on_train_start_sync)
    model.add_callback("on_fit_epoch_start", _on_fit_epoch_start)
    model.add_callback("on_train_batch_start", _on_train_batch_start)
    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    if resume_mgr is not None:
        resume_mgr.write_state(
            status="running",
            total_epochs=target_epochs,
            extra={
                "config_sha256": cfg.config_sha256,
                "dataset_sha256": cfg.dataset_sha256,
            },
        )

    train_kwargs: Dict[str, Any] = {
        "data": str(resolved_yaml),
        "epochs": target_epochs,
        "imgsz": cfg.training.imgsz,
        "batch": cfg.training.batch,
        "workers": cfg.training.workers,
        "device": 0,
        "project": str(run_dir),
        "name": "ultralytics",
        "exist_ok": True,
        "resume": False if is_smoke else bool(resume_from is not None),
        "verbose": True,
    }
    if cfg.training.lr0 is not None:
        train_kwargs["lr0"] = cfg.training.lr0
    if cfg.training.optimizer:
        train_kwargs["optimizer"] = cfg.training.optimizer

    model.train(**train_kwargs)

    if resume_mgr is not None:
        resume_mgr.write_state(
            status="completed",
            total_epochs=target_epochs,
            extra={
                "epoch_history_csv": str(run_dir / "epoch_history.csv"),
            },
        )

    print(f"[train] Completed {cfg.model.family}/{cfg.run_name} -> {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PNAUO YOLO configuration.")
    parser.add_argument("--config", type=Path, required=True, help="Path to run YAML.")
    parser.add_argument("--epochs", type=int, default=None, help="Override target epochs.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run real training even if committed epochs already meet target_epochs.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run an isolated 1-epoch smoke test under runs/_smoke/ with resume disabled.",
    )
    parser.add_argument(
        "--mig-lease",
        type=Path,
        default=Path("cache/mig_session.json"),
        help="Session MIG lease file written by the TUI.",
    )
    parser.add_argument(
        "--probe-if-missing",
        action="store_true",
        help="Fallback to single MIG probe if no lease/env is set.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=3.0,
        help="Minimum free VRAM for fallback probe (default: 3.0).",
    )
    args = parser.parse_args()

    root = Path(".").resolve()
    lease_path = args.mig_lease if args.mig_lease.is_absolute() else root / args.mig_lease
    lease_info = _apply_mig_lease(
        lease_path=lease_path,
        probe_if_missing=args.probe_if_missing,
        min_free_gb=args.min_free_gb,
    )
    if lease_info:
        print(f"[train] GPU binding: {lease_info}")

    cfg = load_run_config(args.config.resolve(), project_root=root)
    run_training(cfg, args)


if __name__ == "__main__":
    main()