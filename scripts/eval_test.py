#!/usr/bin/env python3
"""
scripts/eval_test.py

Run from the PNAUO/ project root to evaluate a trained PNAUO run on the test
split using source-aware masking. Writes:
  - metrics_final.json
  - per_class_test_metrics.csv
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
from src.manifest_router import ManifestRouter
from src.metrics_io import write_metrics_final, write_per_class_metrics_csv
from src.resume_io import ResumeManager
from src.validator import DetectionBox, SampleEvalRecord, SourceAwareValidator


def _apply_mig_lease(
    lease_path: Path,
    probe_if_missing: bool,
    min_free_gb: float,
) -> Optional[Dict[str, Any]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return {"source": "env", "uuid": os.environ["CUDA_VISIBLE_DEVICES"]}

    if lease_path.is_file():
        payload = json.loads(lease_path.read_text(encoding="utf-8"))
        uuid = payload.get("selected_uuid") or payload.get("uuid")
        if uuid:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(uuid)
            return {"source": "lease", "path": str(lease_path), "uuid": str(uuid)}

    if not probe_if_missing:
        raise RuntimeError(
            f"No MIG lease found at '{lease_path}' and CUDA_VISIBLE_DEVICES is unset. "
            "Launch via the TUI or pass --probe-if-missing."
        )

    from scripts.mig_session import select_best_mig_device

    sel = select_best_mig_device(min_free_gb=min_free_gb, set_env=True, quiet=False)
    return {"source": "fallback_probe", "uuid": sel.uuid, "free_gb": sel.free_gb}


def _collect_test_images(cfg: RunConfig, router: ManifestRouter) -> List[Dict[str, Any]]:
    """Collect test image paths and ground-truth boxes for unified or expert runs."""
    items: List[Dict[str, Any]] = []
    if cfg.data.mode == "expert":
        source_dirs = [cfg.data.yaml_path.parent]
    else:
        source_dirs = [cfg.data_root / "PP22", cfg.data_root / "UAD"]

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for ds_dir in source_dirs:
        img_dir = ds_dir / "images" / "test"
        lbl_dir = ds_dir / "labels" / "test"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.rglob("*")):
            if not (img_path.is_file() and img_path.suffix.lower() in exts):
                continue
            routing = router.route(str(img_path))
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            gt_boxes: List[DetectionBox] = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(float(parts[0]))
                    xc, yc, w, h = (float(x) for x in parts[1:5])
                    xyxy = (xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0)
                    gt_boxes.append(DetectionBox(class_id=cid, conf=1.0, xyxy=xyxy))
            items.append(
                {
                    "img_path": img_path,
                    "source": routing.source,
                    "annotated_classes": routing.annotated_classes,
                    "gt_boxes": gt_boxes,
                }
            )
    return items


def run_eval(cfg: RunConfig, args: argparse.Namespace) -> None:
    run_dir = cfg.run_dir
    resume_mgr = ResumeManager(run_dir=run_dir)

    if args.checkpoint is not None:
        ckpt = args.checkpoint.resolve()
    elif resume_mgr.best_ckpt.is_file():
        ckpt = resume_mgr.best_ckpt
    elif resume_mgr.last_ckpt.is_file():
        ckpt = resume_mgr.last_ckpt
    else:
        raise FileNotFoundError(f"No checkpoint found under {resume_mgr.checkpoints_dir}")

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

    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(ckpt))
    _ = model.val(
        data=str(resolved_yaml),
        split="test",
        imgsz=cfg.training.imgsz,
        batch=cfg.training.batch,
        workers=cfg.training.workers,
        device=0,
        verbose=False,
    )

    items = _collect_test_images(cfg, router)
    records: List[SampleEvalRecord] = []
    img_paths = [str(it["img_path"]) for it in items]

    if img_paths:
        preds_stream = model.predict(
            source=img_paths,
            imgsz=cfg.training.imgsz,
            conf=args.conf,
            device=0,
            stream=True,
            verbose=False,
        )
        for it, res in zip(items, preds_stream):
            pred_boxes: List[DetectionBox] = []
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxyn = boxes.xyxyn.detach().cpu().tolist()
                confs = boxes.conf.detach().cpu().tolist()
                clss = boxes.cls.detach().cpu().tolist()
                for xyxy, score, cid in zip(xyxyn, confs, clss):
                    pred_boxes.append(
                        DetectionBox(
                            class_id=int(cid),
                            conf=float(score),
                            xyxy=(
                                float(xyxy[0]),
                                float(xyxy[1]),
                                float(xyxy[2]),
                                float(xyxy[3]),
                            ),
                        )
                    )
            records.append(
                SampleEvalRecord(
                    sample_id=str(it["img_path"]),
                    source=it["source"],
                    annotated_classes=it["annotated_classes"],
                    gt_boxes=it["gt_boxes"],
                    pred_boxes=pred_boxes,
                )
            )

    validator = SourceAwareValidator(
        router=router,
        class_names=cfg.model.names,
        conf_threshold=args.conf,
    )
    eval_out = validator.evaluate(records)

    metrics_path = write_metrics_final(
        run_dir=run_dir,
        run_name=cfg.run_name,
        model_family=cfg.model.family,
        alpha=cfg.masking.alpha,
        source_aware_metrics={
            "checkpoint": str(ckpt),
            "conf_threshold": args.conf,
            **eval_out["summary"],
        },
        config_sha256=cfg.config_sha256,
        dataset_sha256=cfg.dataset_sha256,
    )
    per_class_path = write_per_class_metrics_csv(
        run_dir=run_dir,
        split_name="test",
        rows=eval_out["per_class_rows"],
    )
    resume_mgr.write_state(
        status="completed",
        extra={"metrics_final": str(metrics_path), "per_class_test": str(per_class_path)},
    )
    print(
        f"[eval_test] {cfg.model.family}/{cfg.run_name} -> "
        f"mAP50={eval_out['summary']['mAP50']:.4f} "
        f"mAP50-95={eval_out['summary']['mAP50-95']:.4f} "
        f"wrote {metrics_path.name}, {per_class_path.name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PNAUO run on the test split.")
    parser.add_argument("--config", type=Path, required=True, help="Path to run YAML.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit .pt override.")
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold.")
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
        print(f"[eval_test] GPU binding: {lease_info}")

    cfg = load_run_config(args.config.resolve(), project_root=root)
    run_eval(cfg, args)


if __name__ == "__main__":
    main()