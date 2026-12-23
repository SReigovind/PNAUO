#!/usr/bin/env python3
"""
scripts/bench_stream.py

Run from the PNAUO/ project root to execute paced 30 FPS streaming benchmarks
across the 5 PNAUO configurations:
  1. dual_expert (PP22 expert + UAD expert)
  2. unified_alpha_0.0
  3. unified_alpha_0.25
  4. unified_alpha_0.5
  5. unified_alpha_1.0

Writes stream_summary.json and stream_summary.csv via src/metrics_io.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics_io import write_stream_summary
from src.stream_bench import (
    StreamConfigSpec,
    collect_stream_frames,
    run_paced_stream_benchmark,
)


def _resolve_checkpoint(runs_dir: Path, model_family: str, run_name: str, prefer: str = "best.pt") -> Path:
    ckpt_dir = runs_dir / model_family / run_name / "checkpoints"
    preferred = ckpt_dir / prefer
    if preferred.is_file():
        return preferred
    fallback = ckpt_dir / ("last.pt" if prefer == "best.pt" else "best.pt")
    return fallback


def build_five_configs(
    runs_dir: Path,
    model_family: str,
    target_fps: float,
    imgsz: int,
    conf: float,
    device: str,
    half: bool,
    warmup_frames: int,
    max_frames: int,
    checkpoint_name: str,
    explicit_experts: Optional[List[Path]] = None,
) -> List[StreamConfigSpec]:
    if explicit_experts and len(explicit_experts) == 2:
        expert_weights = explicit_experts
    else:
        pp22_ckpt = _resolve_checkpoint(runs_dir, model_family, "expert_pp22", checkpoint_name)
        uad_ckpt = _resolve_checkpoint(runs_dir, model_family, "expert_uad", checkpoint_name)
        expert_weights = [pp22_ckpt, uad_ckpt]

    specs: List[StreamConfigSpec] = [
        StreamConfigSpec(
            config_name=f"{model_family}_dual_expert",
            mode="dual_expert",
            alpha=None,
            weights=expert_weights,
            target_fps=target_fps,
            imgsz=imgsz,
            conf=conf,
            device=device,
            half=half,
            warmup_frames=warmup_frames,
            max_frames=max_frames,
        )
    ]

    for alpha in (0.0, 0.25, 0.5, 1.0):
        alpha_tag = "0.0" if alpha == 0.0 else str(alpha)
        run_name = f"unified_alpha_{alpha_tag}"
        ckpt = _resolve_checkpoint(runs_dir, model_family, run_name, checkpoint_name)
        specs.append(
            StreamConfigSpec(
                config_name=f"{model_family}_{run_name}",
                mode="unified",
                alpha=alpha,
                weights=[ckpt],
                target_fps=target_fps,
                imgsz=imgsz,
                conf=conf,
                device=device,
                half=half,
                warmup_frames=warmup_frames,
                max_frames=max_frames,
            )
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paced 30 FPS streaming benchmark for the 5 PNAUO configs."
    )
    parser.add_argument("--model", choices=("yolo11s", "yolo26s"), default="yolo26s")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 half precision.")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--checkpoint", choices=("best.pt", "last.pt"), default="best.pt")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output dir for stream_summary.{json,csv} (default: runs/<model>/stream_bench).",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip any config whose checkpoint(s) do not exist yet (useful for smoke tests).",
    )
    args = parser.parse_args()

    root = Path(".").resolve()
    runs_dir = (root / args.runs_dir).resolve()
    data_root = (root / args.data_root).resolve()
    out_dir = (
        (root / args.output_dir).resolve()
        if args.output_dir
        else runs_dir / args.model / "stream_bench"
    )

    source_dirs = [
        data_root / "PP22" / "images" / args.split,
        data_root / "UAD" / "images" / args.split,
    ]
    frames = collect_stream_frames(source_dirs, max_frames=args.max_frames)
    if not frames:
        raise RuntimeError(f"No stream frames found under {source_dirs}")

    specs = build_five_configs(
        runs_dir=runs_dir,
        model_family=args.model,
        target_fps=args.fps,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        half=not args.fp32,
        warmup_frames=args.warmup,
        max_frames=args.max_frames,
        checkpoint_name=args.checkpoint,
    )

    summaries = []
    for spec in specs:
        missing = [w for w in spec.weights if not w.is_file()]
        if missing:
            msg = f"[bench_stream] SKIP {spec.config_name}: missing {[str(m) for m in missing]}"
            if args.skip_missing:
                print(msg)
                continue
            raise FileNotFoundError(msg)

        print(f"[bench_stream] Running {spec.config_name} @ {spec.target_fps} FPS ({len(frames)} frames)...")
        summary = run_paced_stream_benchmark(spec, frames)
        summaries.append(summary)
        print(
            f"  -> realized_fps={summary['realized_fps']} p50={summary['latency_p50_ms']}ms "
            f"p95={summary['latency_p95_ms']}ms p99={summary['latency_p99_ms']}ms "
            f"late={summary['frames_late']} dropped={summary['frames_dropped']} "
            f"vram={summary['peak_vram_mb']}MB"
        )

    paths = write_stream_summary(out_dir, summaries)
    print(f"[bench_stream] Wrote {paths['json']} and {paths['csv']}")


if __name__ == "__main__":
    main()