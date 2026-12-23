#!/usr/bin/env python3
"""
src/manifest_router.py

Source-aware sample routing for PNAUO.
Resolves whether an image/sample belongs to `pp22` (class 0: person) or
`uad` (class 1: vehicle) using:
  1. Manifest entries under data/PP22/manifests and data/UAD/manifests (primary)
  2. Normalized path segments (PP22 vs UAD / UADspecialist)
  3. Basename prefix fallback (uid_ / mvi_)
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SOURCE_PP22 = "pp22"
SOURCE_UAD = "uad"
VALID_SOURCES = (SOURCE_PP22, SOURCE_UAD)

DEFAULT_SOURCE_CLASSES: Dict[str, Tuple[int, ...]] = {
    SOURCE_PP22: (0,),
    SOURCE_UAD: (1,),
}


@dataclass(frozen=True)
class RoutingResult:
    source: str
    method: str
    annotated_classes: Tuple[int, ...]


class SourceRoutingError(ValueError):
    """Raised when strict routing cannot determine a sample's dataset source."""


def _canonical_source(raw: str) -> Optional[str]:
    token = raw.strip().lower()
    if token in {"pp22", "personpath22", "person", "pedestrian"}:
        return SOURCE_PP22
    if token in {"uad", "uads", "uadspecialist", "detrac", "ua-detrac", "vehicle"}:
        return SOURCE_UAD
    return None


def _normalize_key(identifier: str) -> str:
    p = Path(identifier.replace("\\", "/"))
    stem = p.stem.lower()
    parts = [part.lower() for part in p.parts if part not in ("", ".", "..")]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return stem


class ManifestRouter:
    """Manifest-backed router with deterministic path and basename fallbacks."""

    def __init__(
        self,
        data_root: Path,
        source_classes: Optional[Dict[str, Sequence[int]]] = None,
        routing_priority: Sequence[str] = ("manifest", "path", "basename_fallback"),
        strict: bool = True,
    ) -> None:
        self.data_root = data_root.resolve()
        merged_classes = {
            k: tuple(int(c) for c in v) for k, v in DEFAULT_SOURCE_CLASSES.items()
        }
        if source_classes:
            for k, v in source_classes.items():
                canon = _canonical_source(k) or k.strip().lower()
                merged_classes[canon] = tuple(int(c) for c in v)
        self.source_classes: Dict[str, Tuple[int, ...]] = merged_classes
        self.routing_priority = tuple(routing_priority)
        self.strict = strict

        self._manifest_by_rel: Dict[str, str] = {}
        self._manifest_by_stem: Dict[str, str] = {}
        self._manifest_entries: int = 0
        self._load_manifests()

    @property
    def manifest_entries(self) -> int:
        return self._manifest_entries

    def _register_entry(self, key: str, source: str) -> None:
        norm_path = key.replace("\\", "/").lstrip("./").lower()
        if norm_path:
            self._manifest_by_rel[norm_path] = source
            self._manifest_by_rel[_normalize_key(norm_path)] = source
            stem = Path(norm_path).stem
            if stem:
                self._manifest_by_stem[stem] = source
            self._manifest_entries += 1

    def _ingest_jsonl(self, path: Path, default_source: Optional[str]) -> None:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            src = (
                _canonical_source(str(rec.get("source", "")))
                or _canonical_source(str(rec.get("dataset", "")))
                or default_source
            )
            if src is None:
                continue
            for field_name in ("image", "image_path", "path", "rel_path", "file", "stem"):
                val = rec.get(field_name)
                if isinstance(val, str) and val.strip():
                    self._register_entry(val, src)

    def _ingest_csv(self, path: Path, default_source: Optional[str]) -> None:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return
            lower_fields = {f.lower(): f for f in reader.fieldnames}
            src_col = lower_fields.get("source") or lower_fields.get("dataset")
            path_cols = [
                lower_fields[c]
                for c in ("image", "image_path", "path", "rel_path", "file", "stem")
                if c in lower_fields
            ]
            for row in reader:
                src = _canonical_source(row.get(src_col, "")) if src_col else None
                src = src or default_source
                if src is None:
                    continue
                for col in path_cols:
                    val = (row.get(col) or "").strip()
                    if val:
                        self._register_entry(val, src)

    def _ingest_txt(self, path: Path, default_source: Optional[str]) -> None:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            parts = raw.split("\t") if "\t" in raw else raw.split(",")
            if len(parts) >= 2:
                src = _canonical_source(parts[1]) or default_source
                if src:
                    self._register_entry(parts[0], src)
            elif default_source:
                self._register_entry(parts[0], default_source)

    def _load_manifests(self) -> None:
        manifest_dirs: List[Tuple[Path, Optional[str]]] = [
            (self.data_root / "PP22/manifests", SOURCE_PP22),
            (self.data_root / "UAD/manifests", SOURCE_UAD),
            (self.data_root / "manifests", None),
        ]
        for mdir, default_src in manifest_dirs:
            if not mdir.is_dir():
                continue
            for file_path in sorted(mdir.rglob("*")):
                if not file_path.is_file():
                    continue
                ext = file_path.suffix.lower()
                if ext == ".jsonl":
                    self._ingest_jsonl(file_path, default_src)
                elif ext == ".csv":
                    self._ingest_csv(file_path, default_src)
                elif ext == ".json":
                    try:
                        payload = json.loads(file_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, list):
                        for item in payload:
                            if isinstance(item, dict):
                                src = (
                                    _canonical_source(str(item.get("source", "")))
                                    or default_src
                                )
                                for k in ("image", "image_path", "path", "rel_path", "file"):
                                    if isinstance(item.get(k), str):
                                        self._register_entry(item[k], src or "")
                elif ext in {".txt", ".list"}:
                    self._ingest_txt(file_path, default_src)

    def _route_manifest(self, identifier: str) -> Optional[str]:
        norm = identifier.replace("\\", "/").lstrip("./").lower()
        try:
            rel = str(Path(norm).relative_to(str(self.data_root).lower()))
        except ValueError:
            rel = norm

        for candidate in (rel, norm, _normalize_key(norm)):
            if candidate in self._manifest_by_rel:
                return self._manifest_by_rel[candidate]
        stem = Path(norm).stem
        return self._manifest_by_stem.get(stem)

    def _route_path(self, identifier: str) -> Optional[str]:
        parts = {p.lower() for p in Path(identifier.replace("\\", "/")).parts}
        if "pp22" in parts:
            return SOURCE_PP22
        if "uad" in parts or "uadspecialist" in parts:
            return SOURCE_UAD
        return None

    def _route_basename_fallback(self, identifier: str) -> Optional[str]:
        stem = Path(identifier.replace("\\", "/")).stem.lower()
        if stem.startswith("uid_"):
            return SOURCE_PP22
        if stem.startswith("mvi_"):
            return SOURCE_UAD
        return None

    def route(self, identifier: str) -> RoutingResult:
        resolvers = {
            "manifest": (self._route_manifest, "manifest"),
            "path": (self._route_path, "path"),
            "basename_fallback": (self._route_basename_fallback, "basename_fallback"),
        }
        for stage in self.routing_priority:
            fn, method = resolvers.get(stage, (None, stage))
            if fn is None:
                continue
            src = fn(identifier)
            if src in VALID_SOURCES:
                classes = self.source_classes.get(src, DEFAULT_SOURCE_CLASSES[src])
                return RoutingResult(source=src, method=method, annotated_classes=classes)

        if self.strict:
            raise SourceRoutingError(
                f"Unable to route sample '{identifier}' using priority {self.routing_priority}"
            )
        return RoutingResult(
            source="unknown",
            method="unresolved",
            annotated_classes=(),
        )

    def route_batch(self, identifiers: Iterable[str]) -> List[RoutingResult]:
        return [self.route(ident) for ident in identifiers]