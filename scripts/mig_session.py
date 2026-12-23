#!/usr/bin/env python3
"""
scripts/mig_session.py

Parallel H100 MIG probing and automatic selection for PNAUO.
Spawns an isolated subprocess per MIG UUID so CUDA binds one slice per probe,
prints live VRAM utilization for each slice, and selects the slice with the
most free VRAM (>= min_free_gb, default 3.0 GB). Exits non-zero if no slice
meets the threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_MIG_UUIDS: List[str] = [
    "MIG-efa8ccfd-2143-54d5-baf1-8f664020ef04",
    "MIG-1f695d4f-ec71-5ad3-a117-778dcddf27d1",
    "MIG-be0d4dc8-2244-5ed0-89ec-b674eacb6a9b",
]

MIN_FREE_GB_DEFAULT = 3.0


@dataclass(frozen=True)
class MigSelection:
    uuid: str
    free_gb: float
    total_gb: float
    used_pct: float
    probes: List[Dict[str, Any]]


def probe_mig_device(uuid: str, timeout_sec: float = 30.0) -> Dict[str, Any]:
    """Probe one MIG UUID in an isolated subprocess via torch.cuda.mem_get_info(0)."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = uuid
    probe_code = (
        "import torch; "
        "free, total = torch.cuda.mem_get_info(0); "
        "print(f'{free/1e9:.6f},{total/1e9:.6f}')"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip() or f"exit={res.returncode}"
            return {"uuid": uuid, "ok": False, "error": err}

        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        last_line = lines[-1] if lines else ""
        free_str, total_str = last_line.split(",", 1)
        free_gb = float(free_str)
        total_gb = float(total_str)
        used_gb = max(0.0, total_gb - free_gb)
        used_pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
        return {
            "uuid": uuid,
            "ok": True,
            "free_gb": free_gb,
            "total_gb": total_gb,
            "used_pct": used_pct,
        }
    except Exception as exc:
        return {"uuid": uuid, "ok": False, "error": str(exc)}


def probe_all_mig_devices(
    uuids: Sequence[str] = DEFAULT_MIG_UUIDS,
    timeout_sec: float = 30.0,
) -> List[Dict[str, Any]]:
    """Probe all MIG UUIDs concurrently."""
    uuid_list = list(uuids)
    if not uuid_list:
        return []
    with ThreadPoolExecutor(max_workers=len(uuid_list)) as pool:
        futures = [pool.submit(probe_mig_device, u, timeout_sec) for u in uuid_list]
        return [f.result() for f in futures]


def select_best_mig_device(
    uuids: Sequence[str] = DEFAULT_MIG_UUIDS,
    min_free_gb: float = MIN_FREE_GB_DEFAULT,
    timeout_sec: float = 30.0,
    set_env: bool = True,
    quiet: bool = False,
) -> MigSelection:
    """
    Probe all MIG slices, print their memory utilization, and select the one
    with the most free VRAM (>= min_free_gb). Raises RuntimeError if none qualify.
    """
    results = probe_all_mig_devices(uuids=uuids, timeout_sec=timeout_sec)

    if not quiet:
        print(f"Probing {len(results)} MIG instance(s)...")
        for i, r in enumerate(results):
            if r.get("ok"):
                print(
                    f"  [{i}] {r['uuid']} -> free: {r['free_gb']:.2f} GB / "
                    f"total: {r['total_gb']:.2f} GB ({r['used_pct']:.0f}% used)"
                )
            else:
                print(f"  [{i}] {r['uuid']} -> ERROR: {r.get('error')}")

    eligible = [
        r for r in results if r.get("ok") and float(r["free_gb"]) >= float(min_free_gb)
    ]
    if not eligible:
        raise RuntimeError(
            f"There might not be enough memory for us to perform our experiments "
            f"(required at least {min_free_gb:.2f} GB free VRAM on a MIG slice)."
        )

    best = max(eligible, key=lambda r: float(r["free_gb"]))
    selected_uuid = str(best["uuid"])
    if set_env:
        os.environ["CUDA_VISIBLE_DEVICES"] = selected_uuid

    if not quiet:
        print(
            f"Selected MIG: {selected_uuid} "
            f"({best['free_gb']:.2f} GB free / {best['total_gb']:.2f} GB total)"
        )

    return MigSelection(
        uuid=selected_uuid,
        free_gb=float(best["free_gb"]),
        total_gb=float(best["total_gb"]),
        used_pct=float(best["used_pct"]),
        probes=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe H100 MIG slices and select the one with the most free VRAM."
    )
    parser.add_argument(
        "--uuids",
        nargs="+",
        default=list(DEFAULT_MIG_UUIDS),
        help="MIG UUIDs to probe (defaults to the 3 configured H100 slices).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=MIN_FREE_GB_DEFAULT,
        help="Minimum free VRAM required per slice in GB (default: 3.0).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-probe subprocess timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the selected MIG info as JSON.",
    )
    args = parser.parse_args()

    try:
        selection = select_best_mig_device(
            uuids=args.uuids,
            min_free_gb=args.min_free_gb,
            timeout_sec=args.timeout,
            set_env=True,
            quiet=args.json,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(
            json.dumps(
                {
                    "selected_uuid": selection.uuid,
                    "free_gb": round(selection.free_gb, 3),
                    "total_gb": round(selection.total_gb, 3),
                    "used_pct": round(selection.used_pct, 1),
                    "probes": selection.probes,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()