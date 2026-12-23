#!/usr/bin/env python3
"""
src/config.py

Frozen configuration dataclasses and runtime YAML resolvers for PNAUO.
Eliminates mutable module-level globals by passing explicit RunConfig instances
into trainers, loss maskers, validators, and benchmark runners.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ModelConfig:
    family: str
    weights: str
    head_type: str
    nc: int
    names: Dict[int, str]


@dataclass(frozen=True)
class DataConfig:
    yaml_path: Path
    mode: str
    source_tag: str
    batch: int
    workers: int
    annotated_classes: Tuple[int, ...] = ()
    source_classes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class MaskingConfig:
    mode: str
    alpha: float
    apply_dual_head: bool


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    imgsz: int = 640
    batch: int = 16
    workers: int = 2
    amp: bool = True
    optimizer: str = "AdamW"
    seed: int = 42
    mosaic: float = 0.5
    close_mosaic: int = 5
    mixup: float = 0.0
    copy_paste: float = 0.0
    patience: int = 0
    deterministic: bool = True
    autobatch: bool = False


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    project_root: Path
    data_root: Path
    cache_dir: Path
    runs_dir: Path
    model: ModelConfig
    data: DataConfig
    masking: MaskingConfig
    training: TrainingConfig
    routing_priority: Tuple[str, ...] = ("manifest", "path", "basename_fallback")
    strict_routing: bool = True
    apply_to_dual_head_branches: Tuple[str, ...] = ("one2many", "one2one")
    source_aware_test_scoring: bool = True
    log_unmasked_spillover: bool = True
    atomic_epoch_commits: bool = True
    discard_orphan_tmp: bool = True
    require_contiguous_epochs: bool = True
    config_sha256: str = ""
    dataset_sha256: str = ""

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.model.family / self.run_name


def _load_yaml_dict(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, dict) else {}
    except ImportError:
        return json.loads(path.read_text(encoding="utf-8"))


def _dump_yaml_dict(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore

        text = yaml.safe_dump(data, sort_keys=False)
    except ImportError:
        text = json.dumps(data, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for key, val in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(val, dict)
        ):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _normalize_names(raw_names: Any) -> Dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {idx: str(v) for idx, v in enumerate(raw_names)}
    return {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_digest(
    data_root: Path,
    extra_paths: Optional[Iterable[Path]] = None,
) -> str:
    """Deterministic digest over dataset YAMLs and manifest files under data/."""
    candidates: List[Path] = []
    for rel in (
        Path("pnauo.yaml"),
        Path("PP22/pp22_pnauo.yaml"),
        Path("UAD/detrac_pnauo.yaml"),
        Path("UADspecialist/detrac_specialist.yaml"),
    ):
        p = data_root / rel
        if p.is_file():
            candidates.append(p)

    for sub in ("PP22/manifests", "UAD/manifests"):
        mdir = data_root / sub
        if mdir.is_dir():
            candidates.extend(sorted(mdir.rglob("*")))

    if extra_paths:
        for p in extra_paths:
            if p.is_file():
                candidates.append(p)

    h = hashlib.sha256()
    seen = set()
    for p in sorted(set(candidates)):
        rp = p.resolve()
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        h.update(str(rp.relative_to(data_root.resolve())).encode("utf-8"))
        h.update(b"\0")
        h.update(_sha256_file(rp).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def resolve_dataset_yaml_to_cache(
    dataset_yaml: Path,
    cache_dir: Path,
    run_name: str,
    model_family: str,
) -> Path:
    """
    Resolve a dataset YAML whose `path` is `.` (or relative to itself) into a
    cached YAML with an explicit absolute `path`, preventing Ultralytics CWD bugs.
    """
    dataset_yaml = dataset_yaml.resolve()
    raw = _load_yaml_dict(dataset_yaml)
    dataset_dir = dataset_yaml.parent

    raw_path = raw.get("path", ".")
    path_obj = Path(str(raw_path))
    if not path_obj.is_absolute():
        resolved_root = (dataset_dir / path_obj).resolve()
    else:
        resolved_root = path_obj.resolve()

    resolved_payload = dict(raw)
    resolved_payload["path"] = str(resolved_root)

    out_path = cache_dir / "resolved_yamls" / model_family / run_name / dataset_yaml.name
    _dump_yaml_dict(resolved_payload, out_path)
    return out_path


def load_run_config(config_path: Path, project_root: Optional[Path] = None) -> RunConfig:
    """Load a run YAML, merge its inherited base YAML, and build a frozen RunConfig."""
    cfg_path = config_path.resolve()
    raw_cfg = _load_yaml_dict(cfg_path)

    merged: Dict[str, Any] = {}
    inherits = raw_cfg.get("inherits")
    if inherits:
        base_path = (cfg_path.parent / str(inherits)).resolve()
        if base_path.is_file():
            merged = _deep_merge(merged, _load_yaml_dict(base_path))
    merged = _deep_merge(merged, raw_cfg)

    root = (
        project_root.resolve()
        if project_root is not None
        else (cfg_path.parent.parent.parent).resolve()
    )
    if str(merged.get("project_root", ".")) != ".":
        root = (root / str(merged["project_root"])).resolve()

    data_root = (root / str(merged.get("data_root", "data"))).resolve()
    cache_dir = (root / str(merged.get("cache_dir", "cache"))).resolve()
    runs_dir = (root / str(merged.get("runs_dir", "runs"))).resolve()

    raw_model = merged.get("model", {})
    model_cfg = ModelConfig(
        family=str(raw_model["family"]),
        weights=str(raw_model["weights"]),
        head_type=str(raw_model.get("head_type", "single_head")),
        nc=int(raw_model["nc"]),
        names=_normalize_names(raw_model.get("names", {})),
    )

    raw_train = merged.get("training", {})
    raw_data = merged.get("data", {})
    batch = int(raw_data.get("batch", raw_train.get("batch", 16)))
    workers = int(raw_data.get("workers", raw_train.get("workers", 2)))

    training_cfg = TrainingConfig(
        epochs=int(raw_train.get("epochs", 30)),
        imgsz=int(raw_train.get("imgsz", 640)),
        batch=batch,
        workers=workers,
        amp=bool(raw_train.get("amp", True)),
        optimizer=str(raw_train.get("optimizer", "AdamW")),
        seed=int(raw_train.get("seed", 42)),
        mosaic=float(raw_train.get("mosaic", 0.5)),
        close_mosaic=int(raw_train.get("close_mosaic", 5)),
        mixup=float(raw_train.get("mixup", 0.0)),
        copy_paste=float(raw_train.get("copy_paste", 0.0)),
        patience=int(raw_train.get("patience", 0)),
        deterministic=bool(raw_train.get("deterministic", True)),
        autobatch=bool(raw_train.get("autobatch", False)),
    )

    raw_source_classes = raw_data.get("source_classes", {})
    source_classes: Dict[str, Tuple[int, ...]] = {
        str(k).lower(): tuple(int(c) for c in v)
        for k, v in raw_source_classes.items()
    }
    annotated_classes = tuple(int(c) for c in raw_data.get("annotated_classes", ()))

    data_yaml_rel = Path(str(raw_data["yaml"]))
    data_yaml_abs = (
        data_yaml_rel if data_yaml_rel.is_absolute() else (root / data_yaml_rel).resolve()
    )

    data_cfg = DataConfig(
        yaml_path=data_yaml_abs,
        mode=str(raw_data.get("mode", "unified")),
        source_tag=str(raw_data.get("source_tag", "unified_disjoint")),
        batch=batch,
        workers=workers,
        annotated_classes=annotated_classes,
        source_classes=source_classes,
    )

    raw_mask = merged.get("masking", {})
    masking_cfg = MaskingConfig(
        mode=str(raw_mask.get("mode", "source_aware_cls")),
        alpha=float(raw_mask.get("alpha", 1.0)),
        apply_dual_head=bool(
            raw_mask.get("apply_dual_head", model_cfg.head_type == "dual_head_e2e")
        ),
    )

    raw_loss_mask = merged.get("loss_masking", {})
    raw_eval = merged.get("evaluation", {})
    raw_resume = merged.get("resume", {})

    config_sha = _sha256_file(cfg_path)
    dataset_sha = compute_dataset_digest(data_root, extra_paths=[data_yaml_abs])

    return RunConfig(
        run_name=str(merged.get("run_name", cfg_path.stem)),
        project_root=root,
        data_root=data_root,
        cache_dir=cache_dir,
        runs_dir=runs_dir,
        model=model_cfg,
        data=data_cfg,
        masking=masking_cfg,
        training=training_cfg,
        routing_priority=tuple(
            str(x)
            for x in raw_loss_mask.get(
                "routing_priority", ("manifest", "path", "basename_fallback")
            )
        ),
        strict_routing=bool(raw_loss_mask.get("strict_routing", True)),
        apply_to_dual_head_branches=tuple(
            str(x)
            for x in raw_loss_mask.get(
                "apply_to_dual_head_branches", ("one2many", "one2one")
            )
        ),
        source_aware_test_scoring=bool(
            raw_eval.get("source_aware_test_scoring", True)
        ),
        log_unmasked_spillover=bool(raw_eval.get("log_unmasked_spillover", True)),
        atomic_epoch_commits=bool(raw_resume.get("atomic_epoch_commits", True)),
        discard_orphan_tmp=bool(raw_resume.get("discard_orphan_tmp", True)),
        require_contiguous_epochs=bool(
            raw_resume.get("require_contiguous_epochs", True)
        ),
        config_sha256=config_sha,
        dataset_sha256=dataset_sha,
    )