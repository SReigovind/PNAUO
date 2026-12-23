#!/usr/bin/env python3
"""
scripts/export_tables.py

Run from the PNAUO/ project root to aggregate PNAUO experiment outputs into
publication-ready CSV and LaTeX tables:
  - main_results.{csv,tex}      (from metrics_final.json across models & runs)
  - per_class_test.{csv,tex}     (from per_class_test_metrics.csv)
  - stream_bench.{csv,tex}       (from stream_summary.csv under runs/<model>/stream_bench/)

Designed to fit within the IEEE-GCON 2027 6-page single-blind constraints.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics_io import write_csv_rows

MODELS = ("yolo11s", "yolo26s")
RUN_ORDER = (
    "expert_pp22",
    "expert_uad",
    "unified_alpha_0.0",
    "unified_alpha_0.25",
    "unified_alpha_0.5",
    "unified_alpha_1.0",
)


def _tex_escape(value: Any) -> str:
    s = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or val == "":
        return "--"
    try:
        f = float(val)
        if f != f:  # NaN
            return "--"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return _tex_escape(val)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_latex_table(
    target: Path,
    caption: str,
    label: str,
    columns: Sequence[str],
    rows: Sequence[Dict[str, Any]],
    numeric_cols: Optional[Sequence[str]] = None,
    digits: int = 4,
) -> Path:
    num_set = set(numeric_cols or ())
    align = "".join("r" if c in num_set else "l" for c in columns)

    lines: List[str] = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(f"\\textbf{{{_tex_escape(c)}}}" for c in columns) + r" \\",
        r"\midrule",
    ]

    if not rows:
        lines.append(
            f"\\multicolumn{{{len(columns)}}}{{c}}{{No completed records available}} \\\\"
        )
    else:
        for row in rows:
            cells: List[str] = []
            for col in columns:
                val = row.get(col, "")
                if col in num_set:
                    cells.append(_fmt_num(val, digits=digits))
                else:
                    cells.append(_tex_escape(val))
            lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _run_sort_key(model: str, run_name: str) -> tuple:
    m_idx = MODELS.index(model) if model in MODELS else len(MODELS)
    r_idx = RUN_ORDER.index(run_name) if run_name in RUN_ORDER else len(RUN_ORDER)
    return (m_idx, r_idx, model, run_name)


def collect_runs(runs_dir: Path, strict: bool = False) -> List[tuple]:
    discovered: List[tuple] = []
    if not runs_dir.is_dir():
        if strict:
            raise FileNotFoundError(f"Runs directory not found: {runs_dir}")
        return discovered

    for model in MODELS:
        model_dir = runs_dir / model
        if not model_dir.is_dir():
            continue
        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir() or run_dir.name == "stream_bench":
                continue
            metrics_path = run_dir / "metrics_final.json"
            if not metrics_path.is_file():
                if strict:
                    raise FileNotFoundError(f"Missing metrics_final.json: {metrics_path}")
                continue
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            discovered.append((model, run_dir.name, run_dir, payload))

    discovered.sort(key=lambda item: _run_sort_key(item[0], item[1]))
    return discovered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate PNAUO metrics_final.json, per_class_test_metrics.csv, and stream_summary.csv."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("exports"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if runs_dir or expected artifacts are missing.",
    )
    args = parser.parse_args()

    root = Path(".").resolve()
    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else root / args.runs_dir
    out_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = collect_runs(runs_dir, strict=args.strict)

    # 1. Main results & per-class tables
    main_rows: List[Dict[str, Any]] = []
    per_class_all: List[Dict[str, Any]] = []

    for model, run_name, run_dir, payload in runs:
        src_metrics = payload.get("source_aware_metrics") or {}
        alpha = payload.get("alpha", "")
        main_rows.append(
            {
                "model": model,
                "run": run_name,
                "alpha": alpha,
                "precision": src_metrics.get("precision"),
                "recall": src_metrics.get("recall"),
                "mAP50": src_metrics.get("mAP50"),
                "mAP75": src_metrics.get("mAP75"),
                "mAP50-95": src_metrics.get("mAP50-95"),
                "samples_evaluated": src_metrics.get("samples_evaluated", ""),
            }
        )

        for row in _read_csv(run_dir / "per_class_test_metrics.csv"):
            enriched = {"model": model, "run": run_name, "alpha": alpha}
            enriched.update(row)
            per_class_all.append(enriched)

    main_cols = [
        "model",
        "run",
        "alpha",
        "precision",
        "recall",
        "mAP50",
        "mAP75",
        "mAP50-95",
    ]
    write_csv_rows(
        out_dir / "main_results.csv",
        main_rows,
        fieldnames=main_cols + ["samples_evaluated"],
    )
    _write_latex_table(
        out_dir / "main_results.tex",
        caption="PNAUO source-aware test detection results across YOLO11s and YOLO26s.",
        label="tab:pnauo_main_results",
        columns=main_cols,
        rows=main_rows,
        numeric_cols=("alpha", "precision", "recall", "mAP50", "mAP75", "mAP50-95"),
        digits=4,
    )

    per_class_cols = [
        "model",
        "run",
        "alpha",
        "class_name",
        "source",
        "precision",
        "recall",
        "f1",
        "mAP50",
        "mAP75",
        "mAP50-95",
    ]
    write_csv_rows(out_dir / "per_class_test.csv", per_class_all, fieldnames=per_class_cols)
    _write_latex_table(
        out_dir / "per_class_test.tex",
        caption="Per-class source-masked test metrics.",
        label="tab:pnauo_per_class",
        columns=per_class_cols,
        rows=per_class_all,
        numeric_cols=("alpha", "precision", "recall", "f1", "mAP50", "mAP75", "mAP50-95"),
        digits=4,
    )

    # 2. Streaming benchmark table
    stream_rows: List[Dict[str, Any]] = []
    for model in MODELS:
        summary_csv = runs_dir / model / "stream_bench" / "stream_summary.csv"
        for row in _read_csv(summary_csv):
            enriched = {"model": model}
            enriched.update(row)
            stream_rows.append(enriched)

    stream_cols = [
        "model",
        "config_name",
        "alpha",
        "target_fps",
        "realized_fps",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "frames_late",
        "frames_dropped",
        "peak_vram_mb",
    ]
    write_csv_rows(out_dir / "stream_bench.csv", stream_rows, fieldnames=stream_cols)
    _write_latex_table(
        out_dir / "stream_bench.tex",
        caption="Paced streaming inference benchmarks on H100 MIG.",
        label="tab:pnauo_stream_bench",
        columns=stream_cols,
        rows=stream_rows,
        numeric_cols=(
            "alpha",
            "target_fps",
            "realized_fps",
            "latency_p50_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            "frames_late",
            "frames_dropped",
            "peak_vram_mb",
        ),
        digits=2,
    )

    print(
        f"[export_tables] Exported {len(main_rows)} runs, {len(per_class_all)} per-class rows, "
        f"and {len(stream_rows)} stream rows -> {out_dir}"
    )


if __name__ == "__main__":
    main()