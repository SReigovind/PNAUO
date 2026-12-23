#!/usr/bin/env python3
"""
src/validator.py

Source-aware test/validation evaluator for PNAUO.
Computes per-source, source-masked detection metrics (PP22 scored on class 0,
UAD scored on class 1; specialist runs scored on class 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.manifest_router import ManifestRouter


@dataclass(frozen=True)
class DetectionBox:
    class_id: int
    conf: float
    xyxy: Tuple[float, float, float, float]  # normalized or pixel [x1, y1, x2, y2]


@dataclass(frozen=True)
class SampleEvalRecord:
    sample_id: str
    source: str
    annotated_classes: Tuple[int, ...]
    gt_boxes: List[DetectionBox]
    pred_boxes: List[DetectionBox]


def _iou_matrix(
    boxes_a: np.ndarray, boxes_b: np.ndarray
) -> np.ndarray:
    """Compute IoU matrix of shape [N, M] for [x1, y1, x2, y2] arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _compute_ap_voc11(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Interpolated AP over [0, 0.1, ..., 1.0] (deterministic fallback)."""
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 11):
        mask = recalls >= thr
        ap += float(precisions[mask].max()) if np.any(mask) else 0.0
    return ap / 11.0


def _evaluate_class_at_iou(
    records: Sequence[SampleEvalRecord],
    class_id: int,
    iou_threshold: float,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    preds: List[Tuple[float, str, Tuple[float, float, float, float]]] = []
    gt_by_sample: Dict[str, List[Tuple[float, float, float, float]]] = {}
    total_gt = 0

    for rec in records:
        if class_id not in rec.annotated_classes:
            continue
        gts = [b.xyxy for b in rec.gt_boxes if b.class_id == class_id]
        gt_by_sample[rec.sample_id] = gts
        total_gt += len(gts)
        for b in rec.pred_boxes:
            if b.class_id == class_id:
                preds.append((b.conf, rec.sample_id, b.xyxy))

    preds.sort(key=lambda item: item[0], reverse=True)
    matched_gt: Dict[str, List[bool]] = {
        sid: [False] * len(boxes) for sid, boxes in gt_by_sample.items()
    }

    tp = np.zeros(len(preds), dtype=np.float64)
    fp = np.zeros(len(preds), dtype=np.float64)

    for idx, (conf, sid, pbox) in enumerate(preds):
        _ = conf
        gts = gt_by_sample.get(sid, [])
        if not gts:
            fp[idx] = 1.0
            continue
        ious = _iou_matrix(
            np.asarray([pbox], dtype=np.float32),
            np.asarray(gts, dtype=np.float32),
        )[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_threshold and not matched_gt[sid][best_gt]:
            matched_gt[sid][best_gt] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    tp_sum = float(tp.sum())
    fp_sum = float(fp.sum())
    fn_sum = max(0.0, float(total_gt) - tp_sum)

    # Operating-point precision/recall/F1 at conf_threshold
    op_tp = 0
    op_fp = 0
    op_matched: Dict[str, List[bool]] = {
        sid: [False] * len(boxes) for sid, boxes in gt_by_sample.items()
    }
    op_by_sample: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for rec in records:
        if class_id not in rec.annotated_classes:
            continue
        op_by_sample.setdefault(rec.sample_id, []).extend(
            b.xyxy
            for b in rec.pred_boxes
            if b.class_id == class_id and b.conf >= conf_threshold
        )
    for sid, pboxes in op_by_sample.items():
        gts = gt_by_sample.get(sid, [])
        if not gts:
            op_fp += len(pboxes)
            continue
        iou_mat = _iou_matrix(
            np.asarray(pboxes, dtype=np.float32),
            np.asarray(gts, dtype=np.float32),
        )
        for pi in range(len(pboxes)):
            best_gi = int(np.argmax(iou_mat[pi]))
            if iou_mat[pi, best_gi] >= iou_threshold and not op_matched[sid][best_gi]:
                op_matched[sid][best_gi] = True
                op_tp += 1
            else:
                op_fp += 1
    op_fn = max(0, total_gt - op_tp)

    precision = op_tp / (op_tp + op_fp) if (op_tp + op_fp) > 0 else 0.0
    recall = op_tp / (op_tp + op_fn) if (op_tp + op_fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    if total_gt == 0 or len(preds) == 0:
        ap = 0.0
    else:
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        ap = _compute_ap_voc11(recalls, precisions)

    return {
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(op_tp),
        "fp": int(op_fp),
        "fn": int(op_fn),
        "gt_count": int(total_gt),
        "pred_count_curve": int(tp_sum + fp_sum),
        "fn_curve": int(fn_sum),
    }


class SourceAwareValidator:
    """Evaluates detection records using source-masked ground truth."""

    def __init__(
        self,
        router: ManifestRouter,
        class_names: Dict[int, str],
        conf_threshold: float = 0.25,
    ) -> None:
        self.router = router
        self.class_names = {int(k): str(v) for k, v in class_names.items()}
        self.conf_threshold = float(conf_threshold)

    def evaluate(self, records: Sequence[SampleEvalRecord]) -> Dict[str, Any]:
        iou_50_95 = [0.5 + 0.05 * i for i in range(10)]
        per_class_rows: List[Dict[str, Any]] = []

        source_groups: Dict[str, List[SampleEvalRecord]] = {}
        for rec in records:
            source_groups.setdefault(rec.source, []).append(rec)

        map50_list: List[float] = []
        map75_list: List[float] = []
        map5095_list: List[float] = []
        prec_list: List[float] = []
        rec_list: List[float] = []

        for cid, cname in sorted(self.class_names.items()):
            res50 = _evaluate_class_at_iou(records, cid, 0.50, self.conf_threshold)
            res75 = _evaluate_class_at_iou(records, cid, 0.75, self.conf_threshold)
            aps = [
                _evaluate_class_at_iou(records, cid, thr, self.conf_threshold)["ap"]
                for thr in iou_50_95
            ]
            map50_95 = float(np.mean(aps)) if aps else 0.0

            owner_sources = [
                src
                for src, cls_tuple in sorted(self.router.source_classes.items())
                if cid in cls_tuple and src in source_groups
            ]
            source_label = ",".join(owner_sources) if owner_sources else "unknown"

            row = {
                "class_id": cid,
                "class_name": cname,
                "source": source_label,
                "precision": round(res50["precision"], 6),
                "recall": round(res50["recall"], 6),
                "f1": round(res50["f1"], 6),
                "mAP50": round(res50["ap"], 6),
                "mAP75": round(res75["ap"], 6),
                "mAP50-95": round(map50_95, 6),
                "tp": res50["tp"],
                "fp": res50["fp"],
                "fn": res50["fn"],
            }
            per_class_rows.append(row)

            if res50["gt_count"] > 0:
                map50_list.append(res50["ap"])
                map75_list.append(res75["ap"])
                map5095_list.append(map50_95)
                prec_list.append(res50["precision"])
                rec_list.append(res50["recall"])

        summary = {
            "samples_evaluated": len(records),
            "mAP50": round(float(np.mean(map50_list)), 6) if map50_list else 0.0,
            "mAP75": round(float(np.mean(map75_list)), 6) if map50_list else 0.0,
            "mAP50-95": round(float(np.mean(map5095_list)), 6) if map5095_list else 0.0,
            "precision": round(float(np.mean(prec_list)), 6) if prec_list else 0.0,
            "recall": round(float(np.mean(rec_list)), 6) if rec_list else 0.0,
        }

        return {
            "summary": summary,
            "per_class_rows": per_class_rows,
        }


def load_yolo_records_from_split(
    images_dir: Path,
    labels_dir: Path,
    router: ManifestRouter,
    image_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> List[SampleEvalRecord]:
    """Build ground-truth SampleEvalRecord list from YOLO txt labels (preds empty)."""
    records: List[SampleEvalRecord] = []
    if not images_dir.is_dir():
        return records

    for img_path in sorted(images_dir.rglob("*")):
        if not (img_path.is_file() and img_path.suffix.lower() in image_exts):
            continue
        routing = router.route(str(img_path))
        lbl_path = labels_dir / f"{img_path.stem}.txt"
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
        records.append(
            SampleEvalRecord(
                sample_id=str(img_path),
                source=routing.source,
                annotated_classes=routing.annotated_classes,
                gt_boxes=gt_boxes,
                pred_boxes=[],
            )
        )
    return records