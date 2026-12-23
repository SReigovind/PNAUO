#!/usr/bin/env python3
"""
src/stream_bench.py

Paced streaming inference benchmark engine for PNAUO.
Supports:
  - Single-model unified configs (alpha in {0.0, 0.25, 0.5, 1.0})
  - Dual-expert parallel/sequential stream config (PP22 specialist + UAD specialist)
  - Paced frame arrival at target_fps (default 30.0 FPS)
  - Latency percentiles (mean, p50, p95, p99), realized FPS, late/dropped counts,
    and peak VRAM tracking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class StreamConfigSpec:
    config_name: str
    mode: str  # "unified" | "dual_expert"
    alpha: Optional[float]
    weights: List[Path]
    target_fps: float = 30.0
    imgsz: int = 640
    conf: float = 0.25
    device: str = "0"
    half: bool = True
    warmup_frames: int = 30
    max_frames: int = 600
    drop_if_late_factor: float = 2.0


@dataclass
class FrameTiming:
    frame_idx: int
    frame_path: str
    scheduled_time_s: float
    arrival_time_s: float
    latency_ms: float
    late: bool
    dropped: bool
    detections: int


def collect_stream_frames(
    source_dirs: Sequence[Path],
    max_frames: int = 600,
    exts: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> List[Path]:
    ext_set = {e.lower() for e in exts}
    frames: List[Path] = []
    for d in source_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in ext_set:
                frames.append(p)
                if len(frames) >= max_frames:
                    return frames
    return frames


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _load_yolo_models(weights: Sequence[Path], device: str) -> List[Any]:
    from ultralytics import YOLO  # type: ignore

    models = []
    for w in weights:
        if not w.is_file():
            raise FileNotFoundError(f"Checkpoint not found for stream benchmark: {w}")
        models.append(YOLO(str(w)))
    # Touch device attribute if needed; Ultralytics resolves device per predict call
    _ = device
    return models


def _run_single_frame_inference(
    models: Sequence[Any],
    frame_path: Path,
    spec: StreamConfigSpec,
    use_cuda: bool,
) -> Tuple[float, int]:
    start_evt = end_evt = None
    if use_cuda:
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_evt.record()
    t0 = time.perf_counter()

    total_dets = 0
    for model in models:
        results = model.predict(
            source=str(frame_path),
            imgsz=spec.imgsz,
            conf=spec.conf,
            device=spec.device,
            half=spec.half,
            verbose=False,
        )
        if results:
            boxes = getattr(results[0], "boxes", None)
            if boxes is not None and getattr(boxes, "cls", None) is not None:
                total_dets += int(boxes.cls.shape[0])

    if use_cuda and start_evt is not None and end_evt is not None:
        end_evt.record()
        torch.cuda.synchronize()
        latency_ms = float(start_evt.elapsed_time(end_evt))
    else:
        latency_ms = (time.perf_counter() - t0) * 1000.0

    return latency_ms, total_dets


def run_paced_stream_benchmark(
    spec: StreamConfigSpec,
    frames: Sequence[Path],
    progress_callback: Optional[Callable[[int, int, FrameTiming], None]] = None,
) -> Dict[str, Any]:
    if not frames:
        raise ValueError(f"No frames provided for stream benchmark '{spec.config_name}'")

    use_cuda = torch.cuda.is_available() and str(spec.device).lower() != "cpu"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    models = _load_yolo_models(spec.weights, spec.device)
    frame_list = list(frames)[: spec.max_frames]

    # Warmup (excluded from timing & deadline stats)
    warmup_n = min(spec.warmup_frames, len(frame_list))
    for i in range(warmup_n):
        _run_single_frame_inference(models, frame_list[i % len(frame_list)], spec, use_cuda)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    period_s = 1.0 / max(spec.target_fps, 1e-6)
    period_ms = period_s * 1000.0
    drop_threshold_ms = period_ms * spec.drop_if_late_factor

    timings: List[FrameTiming] = []
    stream_start = time.perf_counter()

    for idx, fpath in enumerate(frame_list):
        scheduled = stream_start + idx * period_s
        now = time.perf_counter()
        if now < scheduled:
            time.sleep(scheduled - now)
        arrival = time.perf_counter()

        latency_ms, dets = _run_single_frame_inference(models, fpath, spec, use_cuda)
        late = latency_ms > period_ms
        dropped = latency_ms > drop_threshold_ms

        rec = FrameTiming(
            frame_idx=idx,
            frame_path=str(fpath),
            scheduled_time_s=scheduled,
            arrival_time_s=arrival,
            latency_ms=latency_ms,
            late=late,
            dropped=dropped,
            detections=dets,
        )
        timings.append(rec)
        if progress_callback is not None:
            progress_callback(idx + 1, len(frame_list), rec)

    elapsed_s = max(time.perf_counter() - stream_start, 1e-9)
    latencies = [t.latency_ms for t in timings]
    frames_total = len(timings)
    frames_late = sum(1 for t in timings if t.late)
    frames_dropped = sum(1 for t in timings if t.dropped)
    frames_on_time = frames_total - frames_late

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if use_cuda
        else 0.0
    )

    return {
        "config_name": spec.config_name,
        "mode": spec.mode,
        "alpha": spec.alpha if spec.alpha is not None else "",
        "weights": [str(w) for w in spec.weights],
        "target_fps": float(spec.target_fps),
        "realized_fps": round(frames_on_time / elapsed_s, 4),
        "throughput_fps": round(frames_total / elapsed_s, 4),
        "frames_total": frames_total,
        "frames_late": frames_late,
        "frames_dropped": frames_dropped,
        "late_rate": round(frames_late / frames_total, 6),
        "drop_rate": round(frames_dropped / frames_total, 6),
        "latency_mean_ms": round(float(np.mean(latencies)), 4),
        "latency_p50_ms": round(_percentile(latencies, 50), 4),
        "latency_p95_ms": round(_percentile(latencies, 95), 4),
        "latency_p99_ms": round(_percentile(latencies, 99), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_s": round(elapsed_s, 4),
    }