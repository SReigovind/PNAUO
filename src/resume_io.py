#!/usr/bin/env python3
"""
src/resume_io.py

Atomic per-epoch resume state management for PNAUO training runs.
Contracts:
  - Discard orphaned *.tmp files inside runs/<model>/<run>/epochs/ on startup
  - Commit each completed epoch via epoch_XXX.json.tmp -> atomic os.replace()
  - Verify contiguous epoch indices starting from 1 (or 0-indexed if configured)
  - Derive/repair run state.json from committed epoch files
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ResumeIntegrityError(RuntimeError):
    """Raised when committed epoch records are non-contiguous or corrupted."""


@dataclass(frozen=True)
class ResumePlan:
    run_dir: Path
    checkpoints_dir: Path
    epochs_dir: Path
    last_ckpt: Path
    best_ckpt: Path
    committed_epochs: Tuple[int, ...]
    next_epoch: int
    can_resume_weights: bool
    orphans_removed: Tuple[str, ...]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    shutil.copyfile(src, tmp_path)
    with tmp_path.open("r+b") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp_path, dst)


class ResumeManager:
    """Manages checkpoints, atomic epoch JSON commits, and resume validation."""

    def __init__(
        self,
        run_dir: Path,
        discard_orphan_tmp: bool = True,
        require_contiguous_epochs: bool = True,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.epochs_dir = self.run_dir / "epochs"
        self.state_path = self.run_dir / "state.json"
        self.last_ckpt = self.checkpoints_dir / "last.pt"
        self.best_ckpt = self.checkpoints_dir / "best.pt"
        self.discard_orphan_tmp = discard_orphan_tmp
        self.require_contiguous_epochs = require_contiguous_epochs

    def ensure_dirs(self) -> None:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.epochs_dir.mkdir(parents=True, exist_ok=True)

    def cleanup_orphan_tmp(self) -> List[str]:
        """Remove leftover *.tmp* artifacts under epochs/ and checkpoints/."""
        removed: List[str] = []
        if not self.discard_orphan_tmp:
            return removed
        for folder in (self.epochs_dir, self.checkpoints_dir):
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and (p.suffix == ".tmp" or ".tmp." in p.name):
                    p.unlink(missing_ok=True)
                    removed.append(str(p.relative_to(self.run_dir)))
        return removed

    def list_committed_epochs(self) -> List[Tuple[int, Path]]:
        """Return sorted (epoch_num, path) for valid epoch_XXX.json files."""
        if not self.epochs_dir.is_dir():
            return []
        entries: List[Tuple[int, Path]] = []
        for p in sorted(self.epochs_dir.glob("epoch_*.json")):
            stem = p.stem  # e.g. epoch_001
            parts = stem.split("_", 1)
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            epoch_num = int(parts[1])
            entries.append((epoch_num, p))
        entries.sort(key=lambda item: item[0])
        return entries

    def load_epoch_records(self) -> List[Dict[str, Any]]:
        """Load and validate all committed epoch JSON records in order."""
        entries = self.list_committed_epochs()
        records: List[Dict[str, Any]] = []
        expected = 1
        for epoch_num, path in entries:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ResumeIntegrityError(
                    f"Corrupted epoch JSON '{path}': {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise ResumeIntegrityError(f"Epoch JSON '{path}' is not an object.")
            rec_epoch = int(payload.get("epoch", epoch_num))
            if rec_epoch != epoch_num:
                raise ResumeIntegrityError(
                    f"Epoch mismatch in '{path}': filename={epoch_num}, payload={rec_epoch}"
                )
            if self.require_contiguous_epochs and epoch_num != expected:
                raise ResumeIntegrityError(
                    f"Non-contiguous epoch history in {self.epochs_dir}: "
                    f"expected epoch_{expected:03d}.json, found epoch_{epoch_num:03d}.json"
                )
            records.append(payload)
            expected += 1
        return records

    def prepare_resume(self, target_epochs: int) -> ResumePlan:
        """Clean orphan temps, verify contiguous history, and compute next epoch."""
        self.ensure_dirs()
        removed = self.cleanup_orphan_tmp()
        records = self.load_epoch_records()
        committed = tuple(int(r["epoch"]) for r in records)
        last_epoch = committed[-1] if committed else 0
        next_epoch = min(last_epoch + 1, target_epochs + 1) if target_epochs > 0 else last_epoch + 1
        if committed and last_epoch < target_epochs:
            next_epoch = last_epoch + 1
        elif not committed:
            next_epoch = 1

        can_resume = self.last_ckpt.is_file() and len(committed) > 0
        plan = ResumePlan(
            run_dir=self.run_dir,
            checkpoints_dir=self.checkpoints_dir,
            epochs_dir=self.epochs_dir,
            last_ckpt=self.last_ckpt,
            best_ckpt=self.best_ckpt,
            committed_epochs=committed,
            next_epoch=next_epoch,
            can_resume_weights=can_resume,
            orphans_removed=tuple(removed),
        )
        self.write_state(
            status="prepared",
            total_epochs=target_epochs,
            completed_epochs=len(committed),
            best_metric=self._best_metric(records),
        )
        return plan

    @staticmethod
    def _best_metric(records: List[Dict[str, Any]]) -> Optional[float]:
        scores: List[float] = []
        for rec in records:
            metrics = rec.get("metrics", {})
            if isinstance(metrics, dict):
                val = metrics.get("mAP50-95")
                if isinstance(val, (int, float)):
                    scores.append(float(val))
        return max(scores) if scores else None

    def commit_epoch(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        losses: Optional[Dict[str, Any]] = None,
        last_checkpoint_src: Optional[Path] = None,
        best_checkpoint_src: Optional[Path] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically persist checkpoints (if supplied) and epoch_XXX.json."""
        self.ensure_dirs()
        if last_checkpoint_src is not None and last_checkpoint_src.is_file():
            _atomic_copy_file(last_checkpoint_src, self.last_ckpt)
        if best_checkpoint_src is not None and best_checkpoint_src.is_file():
            _atomic_copy_file(best_checkpoint_src, self.best_ckpt)

        record: Dict[str, Any] = {
            "epoch": int(epoch),
            "committed_utc": _utc_now_iso(),
            "metrics": metrics,
            "losses": losses or {},
        }
        if extra:
            record["extra"] = extra

        epoch_path = self.epochs_dir / f"epoch_{int(epoch):03d}.json"
        _atomic_write_json(epoch_path, record)

        records = self.load_epoch_records()
        self.write_state(
            status="in_progress",
            completed_epochs=len(records),
            best_metric=self._best_metric(records),
        )
        return epoch_path

    def write_state(
        self,
        status: str,
        total_epochs: Optional[int] = None,
        completed_epochs: Optional[int] = None,
        best_metric: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        existing: Dict[str, Any] = {}
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}

        state: Dict[str, Any] = {
            "run_dir": str(self.run_dir),
            "status": status,
            "updated_utc": _utc_now_iso(),
            "total_epochs": (
                total_epochs if total_epochs is not None else existing.get("total_epochs")
            ),
            "completed_epochs": (
                completed_epochs
                if completed_epochs is not None
                else existing.get("completed_epochs", 0)
            ),
            "best_mAP50_95": (
                best_metric if best_metric is not None else existing.get("best_mAP50_95")
            ),
            "last_checkpoint": str(self.last_ckpt) if self.last_ckpt.is_file() else None,
            "best_checkpoint": str(self.best_ckpt) if self.best_ckpt.is_file() else None,
        }
        if extra:
            state["extra"] = extra
        _atomic_write_json(self.state_path, state)
        return self.state_path