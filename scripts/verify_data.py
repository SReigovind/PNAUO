#!/usr/bin/env python3
"""
scripts/verify_data.py

Run from the PNAUO/ project root to audit dataset hygiene under data/:
  - data/pnauo.yaml, data/PP22/pp22_pnauo.yaml, data/UADspecialist/detrac_specialist.yaml
  - PP22/labels/{train,val,test}        -> expected class {0}
  - UAD/labels/{train,val,test}         -> expected class {1}
  - UADspecialist/labels/{train,val,test} -> expected class {0}
  - Stale *.cache files under data/ and cache/
  - Cross-split sequence overlap / leakage

Default is read-only audit; pass --clean-cache to remove stale *.cache files,
and --strict to exit non-zero on warnings/errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TARGETS: List[Dict[str, Any]] = [
    {
        "key": "pp22",
        "dir": Path("PP22"),
        "yaml": Path("PP22/pp22_pnauo.yaml"),
        "expected_classes": {0},
    },
    {
        "key": "uad",
        "dir": Path("UAD"),
        "expected_classes": {1},
    },
    {
        "key": "uad_specialist",
        "dir": Path("UADspecialist"),
        "yaml": Path("UADspecialist/detrac_specialist.yaml"),
        "expected_classes": {0},
    },
]


def _load_yaml_simple(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, dict) else {}
    except Exception:
        parsed: Dict[str, Any] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            parsed[k.strip()] = v.strip().strip('"').strip("'")
        return parsed


def _parse_class_token(token: str) -> Tuple[bool, str]:
    try:
        ival = int(token)
        if str(ival) == token.strip():
            return True, str(ival)
    except ValueError:
        pass
    try:
        fval = float(token)
        if fval.is_integer():
            return True, str(int(fval))
        return False, str(fval)
    except ValueError:
        return False, token


def _extract_sequence_id(stem: str, source_key: str) -> str:
    """Extract sequence key for PP22 (uid_vid_<seq>) and UA-DETRAC (mvi_<seq>)."""
    s = stem.lower()

    m_pp22 = re.match(r"^(uid_vid_[a-z0-9]+)", s)
    if m_pp22:
        return f"pp22:{m_pp22.group(1)}"

    m_detrac = re.search(r"(mvi_[a-z0-9]+)", s)
    if m_detrac:
        return f"uad:{m_detrac.group(1)}"

    m_seq = re.search(r"(?:seq|track|clip)[_-]?([a-z0-9]+)", s)
    if m_seq:
        return f"{source_key}:{m_seq.group(1)}"

    if "_" in s:
        return f"{source_key}:{s.split('_', 1)[0]}"
    return f"{source_key}:{s}"


def _collect_images(img_dir: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if not img_dir.is_dir():
        return out
    for p in img_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out[p.stem] = p
    return out


def _collect_labels(lbl_dir: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if not lbl_dir.is_dir():
        return out
    for p in lbl_dir.rglob("*.txt"):
        out[p.stem] = p
    return out


def _audit_labels(
    label_paths: Iterable[Path], expected_classes: Set[int]
) -> Dict[str, Any]:
    expected_str = {str(c) for c in expected_classes}
    class_counts: Counter[str] = Counter()
    unexpected_counts: Counter[str] = Counter()
    empty_files = 0
    malformed_lines = 0
    mismatch_files = 0
    sample_mismatches: List[Dict[str, Any]] = []

    for path in label_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty_files += 1
            continue

        file_has_mismatch = False
        for idx, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) < 5:
                malformed_lines += 1
                file_has_mismatch = True
                continue
            is_clean, cls_str = _parse_class_token(parts[0])
            class_counts[cls_str] += 1
            if not (is_clean and cls_str in expected_str):
                unexpected_counts[cls_str] += 1
                file_has_mismatch = True
                if len(sample_mismatches) < 25:
                    sample_mismatches.append(
                        {"file": str(path), "line": idx, "class": cls_str}
                    )

        if file_has_mismatch:
            mismatch_files += 1

    return {
        "empty_files": empty_files,
        "malformed_lines": malformed_lines,
        "mismatch_files": mismatch_files,
        "class_counts": dict(sorted(class_counts.items())),
        "unexpected_counts": dict(sorted(unexpected_counts.items())),
        "sample_mismatches": sample_mismatches,
    }


def _find_cache_files(roots: Iterable[Path]) -> List[Path]:
    found: List[Path] = []
    seen: Set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("*.cache"):
            rp = p.resolve()
            if rp not in seen and p.is_file():
                seen.add(rp)
                found.append(p)
    return sorted(found)


def _check_manifest_routing(data_root: Path, sample_stems: List[str]) -> Dict[str, Any]:
    src_dir = Path(__file__).resolve().parent.parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    try:
        from manifest_router import ManifestRouter  # type: ignore
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    router = ManifestRouter(data_root=data_root, strict=False)
    methods: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    for stem in sample_stems:
        res = router.route(stem)
        methods[res.method] += 1
        sources[res.source] += 1

    return {
        "available": True,
        "manifest_entries": router.manifest_entries,
        "sample_tested": len(sample_stems),
        "methods": dict(methods),
        "sources": dict(sources),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit PNAUO dataset under data/ for label IDs, caches, and leakage."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Dataset root directory (default: data).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache"),
        help="Cache directory to scan for stale *.cache files (default: cache).",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Delete discovered *.cache files after reporting them.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any mismatches, missing splits, or leakage are found.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("cache/verify_data_report.json"),
        help="Output path for JSON audit report.",
    )
    args = parser.parse_args()

    project_root = Path(".").resolve()
    data_root = (project_root / args.data_root).resolve()
    cache_dir = (project_root / args.cache_dir).resolve()

    report: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "data_root": str(data_root),
        "yaml_checks": {},
        "datasets": {},
        "sequence_leakage": {},
        "cache_files": {},
        "manifest_routing": {},
        "issues": [],
    }

    # 1. YAML checks (no separate YAML required inside UAD/)
    unified_yaml = data_root / "pnauo.yaml"
    yaml_targets = [unified_yaml] + [
        data_root / t["yaml"] for t in TARGETS if "yaml" in t
    ]
    for yp in yaml_targets:
        rel = (
            str(yp.relative_to(data_root))
            if yp.is_relative_to(data_root)
            else str(yp)
        )
        if not yp.is_file():
            report["yaml_checks"][rel] = {"exists": False}
            report["issues"].append(f"Missing dataset YAML: {rel}")
            continue
        parsed = _load_yaml_simple(yp)
        raw_path = str(parsed.get("path", ""))
        is_portable = raw_path in {".", "./"}
        report["yaml_checks"][rel] = {
            "exists": True,
            "path": raw_path,
            "portable_dot": is_portable,
            "nc": parsed.get("nc"),
        }
        if not is_portable:
            report["issues"].append(f"YAML {rel} has non-portable path='{raw_path}'")

    # 2. Per-dataset & per-split audit
    split_sequences: Dict[str, Set[str]] = {s: set() for s in SPLITS}
    routing_samples: List[str] = []

    for tgt in TARGETS:
        key = tgt["key"]
        ds_dir = data_root / tgt["dir"]
        expected = set(tgt["expected_classes"])
        ds_report: Dict[str, Any] = {
            "dir": str(ds_dir),
            "exists": ds_dir.is_dir(),
            "expected_classes": sorted(expected),
            "splits": {},
            "total_images": 0,
            "total_labels": 0,
            "total_mismatch_files": 0,
            "total_empty_files": 0,
            "total_malformed_lines": 0,
        }

        if not ds_dir.is_dir():
            report["issues"].append(f"Missing dataset directory: {ds_dir}")
            report["datasets"][key] = ds_report
            continue

        for split in SPLITS:
            img_map = _collect_images(ds_dir / "images" / split)
            lbl_map = _collect_labels(ds_dir / "labels" / split)

            img_stems = set(img_map.keys())
            lbl_stems = set(lbl_map.keys())
            missing_labels = sorted(img_stems - lbl_stems)
            orphan_labels = sorted(lbl_stems - img_stems)

            lbl_audit = _audit_labels(lbl_map.values(), expected)

            for stem in sorted(img_stems):
                split_sequences[split].add(_extract_sequence_id(stem, key))
            if len(routing_samples) < 300:
                for p in sorted(img_map.values())[
                    : max(0, 300 - len(routing_samples))
                ]:
                    routing_samples.append(str(p.relative_to(data_root)))

            split_info = {
                "images": len(img_map),
                "labels": len(lbl_map),
                "missing_labels": len(missing_labels),
                "orphan_labels": len(orphan_labels),
                **lbl_audit,
            }
            ds_report["splits"][split] = split_info
            ds_report["total_images"] += len(img_map)
            ds_report["total_labels"] += len(lbl_map)
            ds_report["total_mismatch_files"] += lbl_audit["mismatch_files"]
            ds_report["total_empty_files"] += lbl_audit["empty_files"]
            ds_report["total_malformed_lines"] += lbl_audit["malformed_lines"]

            if lbl_audit["mismatch_files"] > 0:
                report["issues"].append(
                    f"{key}/{split}: {lbl_audit['mismatch_files']} label files have unexpected class IDs "
                    f"{lbl_audit['unexpected_counts']}"
                )
            if missing_labels:
                report["issues"].append(
                    f"{key}/{split}: {len(missing_labels)} images missing label .txt"
                )

        report["datasets"][key] = ds_report

    # 3. Cross-split sequence overlap check
    overlaps: Dict[str, List[str]] = {}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        inter = sorted(split_sequences[a] & split_sequences[b])
        overlaps[f"{a}_vs_{b}"] = inter
        if inter:
            report["issues"].append(
                f"Sequence overlap between {a} and {b}: {len(inter)} IDs"
            )
    report["sequence_leakage"] = {
        "counts": {k: len(v) for k, v in overlaps.items()},
        "samples": {k: v[:20] for k, v in overlaps.items()},
    }

    # 4. Stale *.cache scan (and optional cleanup)
    cache_files = _find_cache_files([data_root, cache_dir])
    deleted: List[str] = []
    if args.clean_cache:
        for cf in cache_files:
            cf.unlink(missing_ok=True)
            deleted.append(str(cf))
    report["cache_files"] = {
        "found_count": len(cache_files),
        "found": [str(p) for p in cache_files],
        "deleted_count": len(deleted),
    }

    # 5. Manifest routing check
    report["manifest_routing"] = _check_manifest_routing(data_root, routing_samples)

    # Console summary
    print(f"[verify_data] data_root={data_root}")
    for key, ds in report["datasets"].items():
        print(
            f"  - {key}: images={ds['total_images']} labels={ds['total_labels']} "
            f"empty={ds['total_empty_files']} mismatch_files={ds['total_mismatch_files']} "
            f"malformed_lines={ds['total_malformed_lines']}"
        )
    print(f"  - sequence_overlap_counts: {report['sequence_leakage']['counts']}")
    print(f"  - cache_files: found={len(cache_files)} deleted={len(deleted)}")
    print(f"  - issues: {len(report['issues'])}")
    for issue in report["issues"][:20]:
        print(f"    [ISSUE] {issue}")

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written: {args.report_json}")

    if args.strict and report["issues"]:
        sys.exit(1)


if __name__ == "__main__":
    main()