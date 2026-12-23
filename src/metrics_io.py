#!/usr/bin/env python3
"""
src/metrics_io.py

Unified CSV and JSON writers for PNAUO training histories, final test
evaluations, per-class metrics, and streaming benchmark summaries.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def write_json(target: Path, payload: Dict[str, Any]) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    _atomic_write_text(target, text)
    return target


def write_csv_rows(
    target: Path,
    rows: Sequence[Dict[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
) -> Path:
    if fieldnames is None:
        ordered: List[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    ordered.append(k)
        fieldnames = ordered

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)
    return target


def rebuild_epoch_history_csv(
    epoch_records: Iterable[Dict[str, Any]],
    output_csv: Path,
) -> Path:
    """Derive epoch_history.csv deterministically from committed epoch JSONs."""
    rows: List[Dict[str, Any]] = []
    for rec in sorted(epoch_records, key=lambda r: int(r.get("epoch", 0))):
        metrics = rec.get("metrics") or {}
        losses = rec.get("losses") or {}
        row: Dict[str, Any] = {
            "epoch": int(rec["epoch"]),
            "committed_utc": rec.get("committed_utc", ""),
        }
        for k, v in sorted(losses.items()):
            row[f"loss_{k}"] = v
        for k, v in sorted(metrics.items()):
            row[f"metric_{k}"] = v
        rows.append(row)

    fieldnames = [
        "epoch",
        "committed_utc",
        "loss_box",
        "loss_cls",
        "loss_dfl",
        "metric_precision",
        "metric_recall",
        "metric_mAP50",
        "metric_mAP75",
        "metric_mAP50-95",
    ]
    extra_keys: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames and k not in extra_keys:
                extra_keys.append(k)
    return write_csv_rows(output_csv, rows, fieldnames=fieldnames + extra_keys)


def write_metrics_final(
    run_dir: Path,
    run_name: str,
    model_family: str,
    alpha: float,
    source_aware_metrics: Dict[str, Any],
    config_sha256: str = "",
    dataset_sha256: str = "",
) -> Path:
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "model_family": model_family,
        "alpha": alpha,
        "config_sha256": config_sha256,
        "dataset_sha256": dataset_sha256,
        "source_aware_metrics": source_aware_metrics,
    }
    return write_json(run_dir / "metrics_final.json", payload)


def write_per_class_metrics_csv(
    run_dir: Path,
    split_name: str,
    rows: Sequence[Dict[str, Any]],
) -> Path:
    """Write per_class_<split>_metrics.csv (e.g. val, test)."""
    fieldnames = [
        "class_id",
        "class_name",
        "source",
        "precision",
        "recall",
        "f1",
        "mAP50",
        "mAP75",
        "mAP50-95",
        "tp",
        "fp",
        "fn",
    ]
    return write_csv_rows(
        run_dir / f"per_class_{split_name}_metrics.csv",
        rows,
        fieldnames=fieldnames,
    )


def write_stream_summary(
    output_dir: Path,
    summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Path]:
    """Write both stream_summary.json and stream_summary.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = write_json(
        output_dir / "stream_summary.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "configs": list(summaries),
        },
    )
    fieldnames = [
        "config_name",
        "mode",
        "alpha",
        "target_fps",
        "realized_fps",
        "frames_total",
        "frames_late",
        "frames_dropped",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "peak_vram_mb",
    ]
    csv_path = write_csv_rows(
        output_dir / "stream_summary.csv",
        summaries,
        fieldnames=fieldnames,
    )
    return {"json": json_path, "csv": csv_path}