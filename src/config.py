#!/usr/bin/env python3
"""
src/config.py

Configuration dataclasses and YAML loader for PNAUO training, evaluation,
and TUI orchestration.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required to load PNAUO run configs.") from exc


@dataclass
class ModelConfig:
    family: str = "yolo11s"
    weights: str = "yolo11s.pt"
    nc: int = 2


@dataclass
class DataConfig:
    yaml_path: Path = Path("data/pnauo.yaml")
    source_classes: Dict[str, List[int]] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    epochs: int = 50
    imgsz: int = 640
    batch: int = 16
    workers: int = 4
    lr0: Optional[float] = None
    optimizer: Optional[str] = None


@dataclass
class MaskingConfig:
    enabled: bool = True
    alpha: float = 1.0
    mode: str = "cls_weight"
    apply_dual_head: bool = True
    apply_to_dual_head_branches: bool = True


@dataclass
class RunConfig:
    run_name: str
    project_root: Path
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    data_root: Path = field(default_factory=lambda: Path("data"))
    routing_priority: Tuple[str, ...] = ("pp22", "uad")
    strict_routing: bool = False
    apply_to_dual_head_branches: bool = True
    config_sha256: str = ""
    dataset_sha256: str = ""

    @property
    def run_dir(self) -> Path:
        return self.project_root / "runs" / self.model.family / self.run_name

    @property
    def cache_dir(self) -> Path:
        return self.project_root / "cache"


def _resolve_path(raw: Any, base: Path) -> Path:
    p = Path(str(raw))
    return p if p.is_absolute() else (base / p).resolve()


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_specialist_yaml(folder: Path, preferred_names: Tuple[str, ...]) -> Optional[Path]:
    if not folder.is_dir():
        return None
    for name in preferred_names:
        cand = folder / name
        if cand.is_file():
            return cand.resolve()
    yamls = sorted(list(folder.glob("*.yaml")) + list(folder.glob("*.yml")))
    return yamls[0].resolve() if yamls else None


def _resolve_specialist_dataset_yaml(
    run_name: str,
    configured_yaml: Path,
    root: Path,
    data_root: Path,
) -> Path:
    """Resolve specialist dataset YAML from PP22/ or UADSpecialist/ for expert_* runs."""
    low = run_name.strip().lower()
    folders: List[Tuple[Path, Tuple[str, ...]]] = []
    if "pp22" in low:
        folders = [
            (data_root / "PP22", ("pp22.yaml", "dataset.yaml", "data.yaml")),
            (root / "data" / "PP22", ("pp22.yaml", "dataset.yaml", "data.yaml")),
        ]
    elif "uad" in low:
        folders = [
            (data_root / "UADSpecialist", ("uad.yaml", "uad_specialist.yaml", "dataset.yaml", "data.yaml")),
            (root / "data" / "UADSpecialist", ("uad.yaml", "uad_specialist.yaml", "dataset.yaml", "data.yaml")),
        ]

    for folder, names in folders:
        found = _find_specialist_yaml(folder, names)
        if found is not None:
            return found
    return configured_yaml


def load_run_config(config_path: Path, project_root: Optional[Path] = None) -> RunConfig:
    cfg_path = config_path.resolve()
    root = (project_root or Path(".")).resolve()
    raw: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    model_raw = raw.get("model") or {}
    data_raw = raw.get("data") or {}
    train_raw = raw.get("training") or {}
    mask_raw = raw.get("masking") or {}

    inferred_family = str(model_raw.get("family") or cfg_path.parent.name or "yolo11s")
    inferred_run_name = str(raw.get("run_name") or cfg_path.stem)
    nc = int(model_raw.get("nc", 2))
    is_specialist = inferred_run_name.startswith("expert_") or nc <= 1

    model_cfg = ModelConfig(
        family=inferred_family,
        weights=str(model_raw.get("weights") or f"{inferred_family}.pt"),
        nc=nc,
    )

    data_root = _resolve_path(raw.get("data_root", "data"), root)
    yaml_rel = data_raw.get("yaml_path") or data_raw.get("yaml") or "data/pnauo.yaml"
    yaml_path = _resolve_path(yaml_rel, root)
    if is_specialist:
        yaml_path = _resolve_specialist_dataset_yaml(
            run_name=inferred_run_name,
            configured_yaml=yaml_path,
            root=root,
            data_root=data_root,
        )

    source_classes_raw = data_raw.get("source_classes") or {}
    source_classes = {
        str(k): [int(c) for c in (v or [])]
        for k, v in source_classes_raw.items()
    }
    data_cfg = DataConfig(yaml_path=yaml_path, source_classes=source_classes)

    train_cfg = TrainingConfig(
        epochs=int(train_raw.get("epochs", raw.get("epochs", 50))),
        imgsz=int(train_raw.get("imgsz", raw.get("imgsz", 640))),
        batch=int(train_raw.get("batch", raw.get("batch", 16))),
        workers=int(train_raw.get("workers", raw.get("workers", 4))),
        lr0=float(train_raw["lr0"]) if train_raw.get("lr0") is not None else None,
        optimizer=str(train_raw["optimizer"]) if train_raw.get("optimizer") else None,
    )

    mask_enabled = False if is_specialist else bool(mask_raw.get("enabled", True))
    alpha = 1.0 if is_specialist else float(mask_raw.get("alpha", 1.0))
    apply_dual = bool(mask_raw.get("apply_dual_head", True))
    apply_branches = bool(
        mask_raw.get("apply_to_dual_head_branches", raw.get("apply_to_dual_head_branches", True))
    )
    mask_cfg = MaskingConfig(
        enabled=mask_enabled,
        alpha=alpha,
        mode=str(mask_raw.get("mode", "cls_weight")),
        apply_dual_head=apply_dual,
        apply_to_dual_head_branches=apply_branches,
    )

    priority_raw = raw.get("routing_priority") or ("pp22", "uad")
    routing_priority = tuple(str(x) for x in priority_raw)

    cfg_sha = hashlib.sha256(
        json.dumps(raw, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    ds_sha = _file_sha256(yaml_path)

    return RunConfig(
        run_name=inferred_run_name,
        project_root=root,
        model=model_cfg,
        data=data_cfg,
        training=train_cfg,
        masking=mask_cfg,
        data_root=data_root,
        routing_priority=routing_priority,
        strict_routing=bool(raw.get("strict_routing", False)),
        apply_to_dual_head_branches=apply_branches,
        config_sha256=cfg_sha,
        dataset_sha256=ds_sha,
    )


def _resolve_split_target(
    val: str,
    yaml_dir: Path,
    base_dir: Path,
    project_root: Path,
) -> str:
    p = Path(val)
    if p.is_absolute():
        return str(p)
    candidates = [
        (base_dir / p).resolve(),
        (yaml_dir / p).resolve(),
        (project_root / p).resolve(),
        (project_root / "data" / p).resolve(),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str((base_dir / p).resolve())


def resolve_dataset_yaml_to_cache(
    dataset_yaml: Path,
    cache_dir: Path,
    run_name: str,
    model_family: str,
    project_root: Optional[Path] = None,
    cache_tag: str = "",
) -> Path:
    """Write a cached dataset YAML with absolute paths and hash-suffixed filename."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_yaml.is_file():
        return dataset_yaml

    yaml_dir = dataset_yaml.resolve().parent
    root = (project_root or yaml_dir.parent).resolve()
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        return dataset_yaml

    raw_path = data.get("path")
    if raw_path:
        p = Path(str(raw_path))
        if p.is_absolute():
            base_dir = p.resolve()
        elif (yaml_dir / p).exists():
            base_dir = (yaml_dir / p).resolve()
        else:
            base_dir = (root / p).resolve()
    else:
        base_dir = yaml_dir

    data["path"] = str(base_dir)

    for split_key in ("train", "val", "test"):
        val = data.get(split_key)
        if isinstance(val, str) and val:
            data[split_key] = _resolve_split_target(val, yaml_dir, base_dir, root)

    digest_src = f"{dataset_yaml.resolve()}|{_file_sha256(dataset_yaml)}|{cache_tag}"
    short_hash = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:8]
    out_path = cache_dir / f"dataset_{model_family}_{run_name}_{short_hash}.yaml"
    out_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out_path