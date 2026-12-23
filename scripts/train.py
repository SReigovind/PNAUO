#!/usr/bin/env python3
"""
scripts/train.py

Run from the PNAUO/ project root to train one of the 12 PNAUO configurations
(yolo11s / yolo26s x 6 runs) with:
  - Lease-first MIG binding (reuses cache/mig_session.json from TUI without re-probing)
  - Resolved dataset YAML materialized under cache/resolved_yamls/
  - Atomic per-epoch resume via ResumeManager + rebuild_epoch_history_csv
  - Source-aware classification loss masking (no mutable global state)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RunConfig, load_run_config, resolve_dataset_yaml_to_cache
from src.loss_mask import SourceLossMasker, wrap_ultralytics_loss_cls
from src.manifest_router import ManifestRouter
from src.metrics_io import rebuild_epoch_history_csv, write_json
from src.resume_io import ResumeManager


def _apply_mig_lease(
    lease_path: Path,
    probe_if_missing: bool,
    min_free_gb: float,
) -> Optional[Dict[str, Any]]:
    """Bind CUDA_VISIBLE_DEVICES from an existing TUI session lease without re-probing."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return {"source": "env", "uuid": os.environ["CUDA_VISIBLE_DEVICES"]}

    if lease_path.is_file():
        try:
            payload = json.loads(lease_path.read_text(encoding="utf-8"))
            uuid = payload.get("selected_uuid") or payload.get("uuid")
            if uuid:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(uuid)
                return {"source": "lease", "path": str(lease_path), "uuid": str(uuid)}
        except Exception as exc:
            raise RuntimeError(f"Failed to read MIG lease '{lease_path}': {exc}") from exc

    if not probe_if_missing:
        raise RuntimeError(
            f"No MIG lease found at '{lease_path}' and CUDA_VISIBLE_DEVICES is unset. "
            "Launch via the TUI or pass --probe-if-missing."
        )

    from scripts.mig_session import select_best_mig_device

    sel = select_best_mig_device(min_free_gb=min_free_gb, set_env=True, quiet=False)
    return {"source": "fallback_probe", "uuid": sel.uuid, "free_gb": sel.free_gb}


def _extract_ultralytics_epoch_metrics(trainer: Any) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    raw_metrics = getattr(trainer, "metrics", None) or {}
    if isinstance(raw_metrics, dict):
        key_map = {
            "metrics/precision(B)": "precision",
            "metrics/recall(B)": "recall",
            "metrics/mAP50(B)": "mAP50",
            "metrics/mAP75(B)": "mAP75",
            "metrics/mAP50-95(B)": "mAP50-95",
        }
        for src_k, dst_k in key_map.items():
            if src_k in raw_metrics:
                try:
                    metrics[dst_k] = float(raw_metrics[src_k])
                except (TypeError, ValueError):
                    pass
    return metrics


def _extract_ultralytics_losses(trainer: Any) -> Dict[str, float]:
    losses: Dict[str, float] = {}
    loss_items = getattr(trainer, "label_loss_items", None)
    loss_names = ("box", "cls", "dfl")
    t_loss = getattr(trainer, "tloss", None)
    if t_loss is not None:
        try:
            vals = t_loss.detach().cpu().tolist()
            if isinstance(vals, (list, tuple)):
                for i, name in enumerate(loss_names[: len(vals)]):
                    losses[name] = float(vals[i])
        except Exception:
            pass
    _ = loss_items
    return losses


def _seed_epoch_history_from_results_csv(
    ultralytics_dir: Path,
    resume_mgr: ResumeManager,
) -> None:
    """Backfill epoch_XXX.json records from Ultralytics results.csv if missing."""
    csv_path = ultralytics_dir / "results.csv"
    if not csv_path.is_file():
        return
    import csv

    existing = {e for e, _ in resume_mgr.list_committed_epochs()}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            norm = {k.strip(): v.strip() for k, v in row.items() if k}
            ep = int(float(norm.get("epoch", idx)))
            if ep in existing:
                continue

            def _f(key: str) -> Optional[float]:
                val = norm.get(key)
                if val is None or val == "":
                    return None
                try:
                    return float(val)
                except ValueError:
                    return None

            losses = {
                k: v
                for k, v in (
                    ("box", _f("train/box_loss")),
                    ("cls", _f("train/cls_loss")),
                    ("dfl", _f("train/dfl_loss")),
                )
                if v is not None
            }
            metrics = {
                k: v
                for k, v in (
                    ("precision", _f("metrics/precision(B)")),
                    ("recall", _f("metrics/recall(B)")),
                    ("mAP50", _f("metrics/mAP50(B)")),
                    ("mAP50-95", _f("metrics/mAP50-95(B)")),
                )
                if v is not None
            }
            resume_mgr.commit_epoch(epoch=ep, metrics=metrics, losses=losses)


def run_training(cfg: RunConfig, args: argparse.Namespace) -> None:
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    resume_mgr = ResumeManager(
        run_dir=run_dir,
        discard_orphan_tmp=cfg.discard_orphan_tmp,
        require_contiguous_epochs=cfg.require_contiguous_epochs,
    )
    target_epochs = args.epochs if args.epochs is not None else cfg.training.epochs
    plan = resume_mgr.prepare_resume(target_epochs=target_epochs)

    # Rebuild CSV from any already-committed epochs on startup
    existing_records = resume_mgr.load_epoch_records()
    if existing_records:
        rebuild_epoch_history_csv(existing_records, run_dir / "epoch_history.csv")

    if len(plan.committed_epochs) >= target_epochs and not args.force:
        print(
            f"[train] {cfg.model.family}/{cfg.run_name} already has "
            f"{len(plan.committed_epochs)}/{target_epochs} committed epochs. Skipping."
        )
        resume_mgr.write_state(
            status="completed",
            total_epochs=target_epochs,
            completed_epochs=len(plan.committed_epochs),
        )
        return

    resolved_yaml = resolve_dataset_yaml_to_cache(
        dataset_yaml=cfg.data.yaml_path,
        cache_dir=cfg.cache_dir,
        run_name=cfg.run_name,
        model_family=cfg.model.family,
    )

    router = ManifestRouter(
        data_root=cfg.data_root,
        source_classes=cfg.data.source_classes or None,
        routing_priority=cfg.routing_priority,
        strict=cfg.strict_routing,
    )
    masker = SourceLossMasker(
        router=router,
        nc=cfg.model.nc,
        alpha=cfg.masking.alpha,
        mode=cfg.masking.mode,
        source_classes=cfg.data.source_classes or None,
        apply_dual_head=cfg.masking.apply_dual_head,
        dual_head_branches=cfg.apply_to_dual_head_branches,
    )

    write_json(
        run_dir / "run_manifest.json",
        {
            "run_name": cfg.run_name,
            "model_family": cfg.model.family,
            "head_type": cfg.model.head_type,
            "nc": cfg.model.nc,
            "alpha": cfg.masking.alpha,
            "masking_mode": cfg.masking.mode,
            "batch": cfg.training.batch,
            "workers": cfg.training.workers,
            "epochs": target_epochs,
            "resolved_data_yaml": str(resolved_yaml),
            "config_sha256": cfg.config_sha256,
            "dataset_sha256": cfg.dataset_sha256,
            "manifest_entries": router.manifest_entries,
            "orphans_removed": list(plan.orphans_removed),
        },
    )

    from ultralytics import YOLO  # type: ignore

    resume_weights = plan.last_ckpt if plan.can_resume_weights else None
    model = YOLO(str(resume_weights) if resume_weights else cfg.model.weights)

    ultralytics_project = run_dir / "ultralytics"
    ultralytics_name = "train"
    ultralytics_run_dir = ultralytics_project / ultralytics_name

    def _on_train_start(trainer: Any) -> None:
        criterion = getattr(trainer, "criterion", None)
        if criterion is not None and masker.active:
            wrap_ultralytics_loss_cls(criterion, masker)

    def _on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        metrics = _extract_ultralytics_epoch_metrics(trainer)
        losses = _extract_ultralytics_losses(trainer)
        weights_dir = Path(getattr(trainer, "save_dir", ultralytics_run_dir)) / "weights"
        last_src = weights_dir / "last.pt"
        best_src = weights_dir / "best.pt"

        resume_mgr.commit_epoch(
            epoch=epoch_num,
            metrics=metrics,
            losses=losses,
            last_checkpoint_src=last_src if last_src.is_file() else None,
            best_checkpoint_src=best_src if best_src.is_file() else None,
            extra={"alpha": cfg.masking.alpha, "mask_stats": masker.last_stats.__dict__},
        )
        records = resume_mgr.load_epoch_records()
        rebuild_epoch_history_csv(records, run_dir / "epoch_history.csv")

    model.add_callback("on_train_start", _on_train_start)
    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    train_kwargs: Dict[str, Any] = {
        "data": str(resolved_yaml),
        "epochs": target_epochs,
        "imgsz": cfg.training.imgsz,
        "batch": cfg.training.batch,
        "workers": cfg.training.workers,
        "amp": cfg.training.amp,
        "optimizer": cfg.training.optimizer,
        "seed": cfg.training.seed,
        "mosaic": cfg.training.mosaic,
        "close_mosaic": cfg.training.close_mosaic,
        "mixup": cfg.training.mixup,
        "copy_paste": cfg.training.copy_paste,
        "patience": cfg.training.patience,
        "deterministic": cfg.training.deterministic,
        "project": str(ultralytics_project),
        "name": ultralytics_name,
        "exist_ok": True,
        "device": 0,
        "resume": bool(resume_weights),
        "verbose": True,
    }

    resume_mgr.write_state(status="training", total_epochs=target_epochs)
    try:
        model.train(**train_kwargs)
    except Exception as exc:
        resume_mgr.write_state(
            status="failed",
            total_epochs=target_epochs,
            extra={"error": str(exc)},
        )
        raise

    # Mirror final Ultralytics checkpoints into checkpoints/ if callback didn't
    weights_dir = ultralytics_run_dir / "weights"
    if (weights_dir / "last.pt").is_file() and not resume_mgr.last_ckpt.is_file():
        resume_mgr.commit_epoch(
            epoch=target_epochs,
            metrics={},
            last_checkpoint_src=weights_dir / "last.pt",
            best_checkpoint_src=(
                weights_dir / "best.pt" if (weights_dir / "best.pt").is_file() else None
            ),
        )
    _seed_epoch_history_from_results_csv(ultralytics_run_dir, resume_mgr)
    records = resume_mgr.load_epoch_records()
    rebuild_epoch_history_csv(records, run_dir / "epoch_history.csv")
    resume_mgr.write_state(
        status="trained",
        total_epochs=target_epochs,
        completed_epochs=len(records),
    )
    print(f"[train] Completed {cfg.model.family}/{cfg.run_name} -> {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PNAUO YOLO configuration.")
    parser.add_argument("--config", type=Path, required=True, help="Path to run YAML.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count (e.g. 1 for smoke tests).",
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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if target epochs are already committed.",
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