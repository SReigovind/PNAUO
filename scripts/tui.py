#!/usr/bin/env python3
"""
scripts/tui.py

Interactive TUI orchestrator for PNAUO.
- Does NOT auto-probe on startup; press Shift+P to probe MIG slices once per session.
- Once probed (or if a valid lease is reused), probe state becomes LOCKED.
- Runs child scripts IN-TUI (background thread + live pipes), with no
  terminal suspend or "Press Enter" prompts.
- Dedicated keys:
    Models : 1, 2
    Runs   : a, b, c, d, e, f
    Actions: Shift+P (probe), Shift+M (live mem of selected UUID),
             Shift+O (toggle verbose/compact child output),
             Shift+S (smoke/real run), Shift+V (verify),
             Shift+T (train), Shift+L (train all runs sequentially), Shift+E (eval), Shift+B (bench),
             Shift+X (export), Shift+K (kill), Shift+R (restart),
             Shift+A (clear actions pane), Shift+C (clear output pane),
             Shift+Y (copy/export output pane), Shift+Q (quit)
    Scroll : Actions Log -> '-' (up), '+' / '=' (down)
             Output      -> Up Arrow (up), Down Arrow (down)
             Autoscroll is active whenever a pane is at the bottom (offset 0).
- Every session writes an immutable transcript to:
    runs/sessions/<session_id>_<YYYYMMDDTHHMMSSZ>.log
  Clearing panes in the TUI never affects the session transcript.
- On exit: archives cache/mig_session.json with a UTC timestamp backup.
- On restart (Shift+R): kills active child processes/process groups, archives
  the lease, logs the event, and execs a fresh TUI process.
"""

from __future__ import annotations

import argparse
import base64
import curses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mig_session import DEFAULT_MIG_UUIDS, MIN_FREE_GB_DEFAULT, select_best_mig_device
from src.metrics_io import write_json

MODELS: Tuple[str, ...] = ("yolo11s", "yolo26s")
MODEL_LABELS: Tuple[str, ...] = (
    "YOLO11s",
    "YOLO26s",
)

RUN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("expert_pp22", "PP22 only"),
    ("expert_uad", "UAD only"),
    ("unified_alpha_0.0", "alpha=0.0 hard"),
    ("unified_alpha_0.25", "alpha=0.25 soft"),
    ("unified_alpha_0.5", "alpha=0.5 half"),
    ("unified_alpha_1.0", "alpha=1.0 open"),
)
RUN_KEYS: Tuple[str, ...] = ("a", "b", "c", "d", "e", "f")

_ANSI_CSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_ANSI_OSC_RE = re.compile(r"\x1B\][^\x07\x1B]*(?:\x07|\x1B\\)")
_CARET_CSI_RE = re.compile(r"\^\[\[[0-?]*[ -/]*[@-~]")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0B-\x1F\x7F]")
_SCAN_LINE_RE = re.compile(r"^\s*(?:train|val|test)\s*:\s*Scanning\b", re.IGNORECASE)
_SCAN_SPLIT_RE = re.compile(r"^\s*(train|val|test)\s*:\s*Scanning\b", re.IGNORECASE)
_PROGRESS_HINT_RE = re.compile(
    r"(\b\d{1,3}%\s*\|)|(\b\d+/\d+\s*\[)|(\b\d+\.\d+it/s|\bs/it\b)|"
    r"(<\d{1,2}:\d{2})|([????]{3,})|(\bClass\s+Images\s+Instances)|"
    r"(^\d+/\d+\s+\d+(?:\.\d+)?[GMK]?\b)|(^\s*all\s+\d+\s+\d+)|"
    r"(^\s*(?:train|val|test)\s*:\s*Scanning\b)",
    re.IGNORECASE,
)
_TRAIN_ROW_RE = re.compile(r"^\d+/\d+\s+\d+(?:\.\d+)?[gmk]?\b", re.IGNORECASE)
_COMPACT_DROP_RE = re.compile(
    r"^(Ultralytics\b|YOLO\d+[a-z]*\s+summary|Model summary|Transferred\s+\d+|"
    r"optimizer:|lr:|alb:|Plotting labels|freezing layer|"
    r"AMP: checks passed|New https://|WARNING ?? Ultralytics)",
    re.IGNORECASE,
)


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_terminal_text(text: str) -> str:
    text = _ANSI_OSC_RE.sub("", text)
    text = _ANSI_CSI_RE.sub("", text)
    text = _CARET_CSI_RE.sub("", text)
    text = _CTRL_CHAR_RE.sub("", text)
    return text


def _wrap_text(text: str, width: int, subsequent_indent: str = "  ") -> List[str]:
    """Word-wrap text to fit strictly within `width` columns."""
    if width <= 1:
        return [text[:1]] if text else []
    cleaned = _sanitize_terminal_text(text).replace("\t", "    ")
    if not cleaned:
        return [""]
    wrapper = textwrap.TextWrapper(
        width=width,
        subsequent_indent=subsequent_indent if len(subsequent_indent) < width // 2 else "",
        break_long_words=True,
        break_on_hyphens=False,
        replace_whitespace=False,
    )
    out: List[str] = []
    for paragraph in cleaned.splitlines() or [""]:
        wrapped = wrapper.wrap(paragraph)
        out.extend(wrapped if wrapped else [""])
    return out


class RingBuffer:
    def __init__(self, maxlen: int = 4000) -> None:
        self.lines: Deque[str] = deque(maxlen=maxlen)
        self.lock = threading.Lock()

    def append(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)

    def replace_last(self, line: str) -> None:
        with self.lock:
            if self.lines:
                self.lines[-1] = line
            else:
                self.lines.append(line)

    def clear(self) -> None:
        with self.lock:
            self.lines.clear()

    def snapshot(self) -> List[str]:
        with self.lock:
            return list(self.lines)


class SessionTranscript:
    """Append-only per-session documentation file; never truncated or affected by UI clears."""

    def __init__(self, sessions_dir: Path, session_id: str) -> None:
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.path = self.sessions_dir / f"{session_id}_{_utc_stamp()}.log"
        self.lock = threading.Lock()
        self.write_raw(f"=== SESSION START id={session_id} utc={_utc_iso()} ===")

    def write_raw(self, line: str) -> None:
        with self.lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()

    def record(self, stream: str, line: str) -> None:
        self.write_raw(f"[{_utc_iso()}] [{stream}] {_sanitize_terminal_text(line)}")


class OrchestratorLogger:
    def __init__(self, log_path: Path, transcript: SessionTranscript, maxlen: int = 2000) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.transcript = transcript
        self.buffer = RingBuffer(maxlen=maxlen)
        self.file_lock = threading.Lock()

    def log(self, level: str, msg: str) -> None:
        clean_msg = _sanitize_terminal_text(msg)
        line = f"[{_utc_iso()}] [{level}] {clean_msg}"
        self.buffer.append(line)
        self.transcript.record(f"ACTION:{level}", clean_msg)
        with self.file_lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()


class TuiOrchestrator:
    _MIG_ROW_RE = re.compile(
        r"^\|\s*\d+\s+\d+\s+\d+\s+\d+\s*\|\s*(\d+(?:\.\d+)?)\s*MiB\s*/\s*(\d+(?:\.\d+)?)\s*MiB\s*\|",
        re.IGNORECASE,
    )

    def __init__(
        self,
        project_root: Path,
        lease_path: Path,
        log_path: Path,
        sessions_dir: Path,
        session_id: Optional[str] = None,
        min_free_gb: float = MIN_FREE_GB_DEFAULT,
        mig_uuids: Optional[List[str]] = None,
        allow_reuse_lease: bool = True,
        keep_backups: int = 20,
    ) -> None:
        self.project_root = project_root.resolve()
        self.lease_path = (
            lease_path if lease_path.is_absolute() else self.project_root / lease_path
        )
        self.log_path = (
            log_path if log_path.is_absolute() else self.project_root / log_path
        )
        self.sessions_dir = (
            sessions_dir if sessions_dir.is_absolute() else self.project_root / sessions_dir
        )
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.min_free_gb = float(min_free_gb)
        self.mig_uuids = list(mig_uuids or DEFAULT_MIG_UUIDS)
        self.allow_reuse_lease = bool(allow_reuse_lease)
        self.keep_backups = int(keep_backups)

        self.transcript = SessionTranscript(self.sessions_dir, self.session_id)
        self.logger = OrchestratorLogger(self.log_path, self.transcript)
        self.output_buf = RingBuffer(maxlen=6000)

        self.state_lock = threading.Lock()
        self.active_procs: List[subprocess.Popen[Any]] = []
        self.worker_thread: Optional[threading.Thread] = None
        self.busy_label: Optional[str] = None

        self.mem_lock = threading.Lock()
        self.mem_thread: Optional[threading.Thread] = None

        self.lease_data: Dict[str, Any] = {}
        self.probe_locked: bool = False
        self.last_error: str = ""
        self.last_status: str = "ready - Shift+P to probe MIG"
        self.mem_summary: str = "no lease (probe with Shift+P)"
        self.restart_requested: bool = False

        self.model_idx: int = 0
        self.run_idx: int = 0
        self.smoke_mode: bool = False  # False = REAL RUN (config), True = SMOKE (isolated 1ep)
        self.verbose_output: bool = True  # True = VERBOSE, False = COMPACT

        # Scroll offsets from bottom (0 = pinned / autoscrolling)
        self.actions_scroll: int = 0
        self.output_scroll: int = 0
        self._actions_max_scroll: int = 0
        self._output_max_scroll: int = 0
        self._progress_stage: str = ""

    def _prune_old_backups(self) -> None:
        cache_dir = self.lease_path.parent
        if not cache_dir.is_dir() or self.keep_backups <= 0:
            return
        prefix = f"{self.lease_path.stem}_"
        backups = sorted(
            p
            for p in cache_dir.iterdir()
            if p.is_file() and p.name.startswith(prefix) and p.name.endswith(".bak.json")
        )
        if len(backups) > self.keep_backups:
            for old in backups[: len(backups) - self.keep_backups]:
                old.unlink(missing_ok=True)

    def archive_and_erase_lease(self, reason: str) -> Optional[Path]:
        if not self.lease_path.is_file():
            self.logger.log("INFO", f"Lease erase skipped (no lease file); reason={reason}")
            return None

        stamp = _utc_stamp()
        bak_path = self.lease_path.with_name(f"{self.lease_path.stem}_{stamp}.bak.json")
        tmp_bak = bak_path.with_name(f"{bak_path.name}.tmp.{os.getpid()}")
        try:
            content = self.lease_path.read_text(encoding="utf-8")
            tmp_bak.write_text(content, encoding="utf-8")
            os.replace(tmp_bak, bak_path)
            self.lease_path.unlink(missing_ok=True)
            self._prune_old_backups()
            self.logger.log(
                "INFO",
                f"Archived lease -> {bak_path.name} and erased active lease; reason={reason}",
            )
            return bak_path
        except Exception as exc:
            tmp_bak.unlink(missing_ok=True)
            with self.state_lock:
                self.last_error = f"Failed to archive lease: {exc}"
            self.logger.log("ERROR", self.last_error)
            return None

    def try_load_existing_lease(self) -> None:
        if not self.allow_reuse_lease or not self.lease_path.is_file():
            return
        try:
            loaded = json.loads(self.lease_path.read_text(encoding="utf-8"))
            uuid_val = loaded.get("selected_uuid") or loaded.get("uuid")
            if uuid_val:
                self.lease_data = loaded
                self.probe_locked = True
                os.environ["CUDA_VISIBLE_DEVICES"] = str(uuid_val)
                free_gb = loaded.get("free_gb", "-")
                total_gb = loaded.get("total_gb", "-")
                self.mem_summary = (
                    f"lease cached: free={free_gb}GB / total={total_gb}GB (Shift+M to refresh)"
                )
                self.last_status = f"lease loaded ({uuid_val}) - probe LOCKED"
                self.logger.log("INFO", f"Reused existing MIG lease (probe locked): {uuid_val}")
        except Exception as exc:
            self.last_error = f"Corrupt lease ignored: {exc}"
            self.logger.log("WARN", self.last_error)

    def _is_busy(self) -> bool:
        with self.state_lock:
            return self.worker_thread is not None and self.worker_thread.is_alive()

    def _start_worker(self, label: str, target: Any) -> bool:
        if self._is_busy():
            msg = f"Busy ({self.busy_label}). Shift+K to stop."
            with self.state_lock:
                self.last_error = msg
            self.logger.log("WARN", msg)
            return False

        def _runner() -> None:
            with self.state_lock:
                self.busy_label = label
                self.last_status = f"running: {label}"
                self._progress_stage = ""
            try:
                target()
            finally:
                with self.state_lock:
                    self.busy_label = None

        t = threading.Thread(target=_runner, daemon=True)
        with self.state_lock:
            self.worker_thread = t
        t.start()
        return True

    def start_one_shot_probe(self) -> None:
        with self.state_lock:
            if self.probe_locked:
                msg = "Probe LOCKED. Shift+R to restart session."
                self.last_error = msg
                self.logger.log("WARN", msg)
                return

        def _probe_job() -> None:
            self.logger.log("INFO", "One-shot MIG probe started.")
            try:
                sel = select_best_mig_device(
                    uuids=self.mig_uuids,
                    min_free_gb=self.min_free_gb,
                    set_env=True,
                    quiet=True,
                )
                for i, r in enumerate(sel.probes):
                    if r.get("ok"):
                        self.logger.log(
                            "PROBE",
                            f"[{i}] {r['uuid']} free={r['free_gb']:.2f}GB / "
                            f"total={r['total_gb']:.2f}GB ({r['used_pct']:.0f}% used)",
                        )
                    else:
                        self.logger.log("ERROR", f"[{i}] {r['uuid']} probe error: {r.get('error')}")

                lease = {
                    "created_utc": _utc_iso(),
                    "session_id": self.session_id,
                    "selected_uuid": sel.uuid,
                    "free_gb": round(sel.free_gb, 3),
                    "total_gb": round(sel.total_gb, 3),
                    "used_pct": round(sel.used_pct, 1),
                    "min_free_gb": self.min_free_gb,
                    "probes": sel.probes,
                }
                write_json(self.lease_path, lease)
                with self.state_lock:
                    self.lease_data = lease
                    self.probe_locked = True
                    self.last_error = ""
                    self.mem_summary = (
                        f"probe: free={sel.free_gb:.2f}GB / total={sel.total_gb:.2f}GB "
                        f"({sel.used_pct:.0f}% used)"
                    )
                    self.last_status = f"probe LOCKED -> {sel.uuid}"
                self.logger.log(
                    "INFO",
                    f"Selected {sel.uuid} ({sel.free_gb:.2f} GB free). Probe LOCKED.",
                )
            except Exception as exc:
                err = f"MIG probe failed: {exc}"
                with self.state_lock:
                    self.last_error = err
                    self.last_status = "probe failed"
                self.logger.log("ERROR", err)

        self._start_worker("probe_mig", _probe_job)

    def _query_selected_uuid_memory(self, uuid_val: str) -> Optional[str]:
        """Parse MIG Memory-Usage from nvidia-smi by positional index in self.mig_uuids."""
        if uuid_val not in self.mig_uuids or not shutil.which("nvidia-smi"):
            return None
        idx = self.mig_uuids.index(uuid_val)

        try:
            res = subprocess.run(
                ["nvidia-smi"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            return None

        if res.returncode != 0:
            return None

        in_mig_section = False
        mig_rows: List[Tuple[float, float]] = []
        for raw in res.stdout.splitlines():
            line = raw.strip()
            if "MIG devices:" in line:
                in_mig_section = True
                continue
            if not in_mig_section:
                continue
            if line.startswith("+---") and mig_rows and raw.count("+") == 2:
                break
            match = self._MIG_ROW_RE.match(raw)
            if match:
                mig_rows.append((float(match.group(1)), float(match.group(2))))

        if idx >= len(mig_rows):
            return None

        used_mib, total_mib = mig_rows[idx]
        free_mib = max(0.0, total_mib - used_mib)
        pct = (used_mib / total_mib * 100.0) if total_mib > 0 else 0.0
        return (
            f"mig[{idx}]: free={free_mib / 1024:.2f}GB / "
            f"total={total_mib / 1024:.2f}GB ({pct:.0f}% used)"
        )

    def start_selected_mem_check(self) -> None:
        with self.state_lock:
            uuid_val = str(
                self.lease_data.get("selected_uuid") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
            ).strip()
        if not uuid_val:
            msg = "No selected UUID yet. Probe once with Shift+P."
            with self.state_lock:
                self.last_error = msg
            self.logger.log("WARN", msg)
            return

        with self.mem_lock:
            if self.mem_thread is not None and self.mem_thread.is_alive():
                return

            def _mem_job() -> None:
                stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
                summary = self._query_selected_uuid_memory(uuid_val)
                if summary is not None:
                    line = f"{summary} @{stamp}Z"
                    with self.state_lock:
                        self.mem_summary = line
                    self.logger.log("MEM", f"{uuid_val} -> {line}")
                else:
                    line = f"unavailable @{stamp}Z"
                    with self.state_lock:
                        self.mem_summary = line
                    self.logger.log(
                        "WARN",
                        f"Live GPU memory unavailable for {uuid_val} (nvidia-smi MIG table parse failed).",
                    )

            t = threading.Thread(target=_mem_job, daemon=True)
            self.mem_thread = t
            t.start()

    def terminate_all_children(self, grace_sec: float = 3.0) -> int:
        with self.state_lock:
            alive = [p for p in self.active_procs if p.poll() is None]
        killed = 0
        for proc in alive:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            killed += 1

        deadline = time.time() + grace_sec
        for proc in alive:
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.1)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        with self.state_lock:
            self.active_procs = [p for p in self.active_procs if p.poll() is None]
        self.logger.log("INFO", f"Terminated {killed} active child process(es).")
        return killed

    def _has_active_gpu_lease(self) -> bool:
        with self.state_lock:
            return bool(
                self.lease_data.get("selected_uuid") or os.environ.get("CUDA_VISIBLE_DEVICES")
            )

    def _child_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        with self.state_lock:
            uuid_val = self.lease_data.get("selected_uuid") or env.get("CUDA_VISIBLE_DEVICES")
            verbose = self.verbose_output
        if uuid_val:
            env["CUDA_VISIBLE_DEVICES"] = str(uuid_val)
        env["PNAUO_MIG_LEASE"] = str(self.lease_path)
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("TERM", "xterm-256color")
        env.pop("TQDM_DISABLE", None)
        env["YOLO_VERBOSE"] = "True" if verbose else "False"
        return env

    @staticmethod
    def _progress_stage_key(cleaned: str) -> str:
        scan_match = _SCAN_SPLIT_RE.match(cleaned)
        if scan_match:
            return f"scan:{scan_match.group(1).lower()}"

        low = cleaned.lower()
        if _TRAIN_ROW_RE.match(cleaned):
            return "ultralytics_train"
        if low.startswith("all ") or "class images instances" in low:
            return "ultralytics_val"
        prefix = cleaned.split("|", 1)[0]
        prefix = re.sub(r"\d+(?:\.\d+)?\s*(?:g|gb|mib|mb)", "mem", prefix, flags=re.IGNORECASE)
        prefix = re.sub(r"\d+(?:\.\d+)?", "#", prefix)
        return f"bar:{prefix.strip()[:36]}"

    def _ingest_child_chunk(self, chunk: str) -> None:
        """Collapse tqdm/Ultralytics scanning and training progress ticks onto one line."""
        if not chunk:
            return
        segments = chunk.split("\r")
        has_cr = len(segments) > 1
        with self.state_lock:
            verbose = self.verbose_output

        for idx, seg in enumerate(segments):
            cleaned = _sanitize_terminal_text(seg).strip()
            if not cleaned:
                continue
            self.transcript.record("OUTPUT", cleaned)

            if not verbose and _COMPACT_DROP_RE.match(cleaned):
                continue

            is_intermediate_cr = has_cr and idx < len(segments) - 1
            is_progress = is_intermediate_cr or bool(_PROGRESS_HINT_RE.search(cleaned))

            if is_progress:
                stage = self._progress_stage_key(cleaned)
                with self.state_lock:
                    same_stage = stage == self._progress_stage and bool(stage)
                    self._progress_stage = stage
                if same_stage:
                    self.output_buf.replace_last(cleaned)
                else:
                    self.output_buf.append(cleaned)
            else:
                with self.state_lock:
                    self._progress_stage = ""
                self.output_buf.append(cleaned)

    def _append_output(self, line: str) -> None:
        cleaned = _sanitize_terminal_text(line)
        with self.state_lock:
            self._progress_stage = ""
        self.output_buf.append(cleaned)
        self.transcript.record("OUTPUT", cleaned)

    def copy_output_pane(self) -> None:
        lines = self.output_buf.snapshot()
        if not lines:
            self.logger.log("WARN", "Copy skipped: Output pane is empty.")
            return

        payload = "\n".join(lines) + "\n"
        export_dir = self.project_root / "runs" / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        out_file = export_dir / f"output_{self.session_id}_{_utc_stamp()}.txt"
        out_file.write_text(payload, encoding="utf-8")

        copied_via: List[str] = [f"file:{out_file.name}"]
        clipboard_cmds: List[List[str]] = []
        if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
            clipboard_cmds.append(["wl-copy"])
        if os.environ.get("DISPLAY") and shutil.which("xclip"):
            clipboard_cmds.append(["xclip", "-selection", "clipboard"])
        if os.environ.get("DISPLAY") and shutil.which("xsel"):
            clipboard_cmds.append(["xsel", "--clipboard", "--input"])
        if shutil.which("pbcopy"):
            clipboard_cmds.append(["pbcopy"])

        for cmd in clipboard_cmds:
            try:
                res = subprocess.run(
                    cmd,
                    input=payload.encode("utf-8"),
                    capture_output=True,
                    timeout=3,
                )
                if res.returncode == 0:
                    copied_via.append(cmd[0])
                    break
            except Exception:
                continue

        try:
            b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
            if len(b64) <= 250_000:
                sys.stdout.write(f"\x1b]52;c;{b64}\x07")
                sys.stdout.flush()
                copied_via.append("osc52")
        except Exception:
            pass

        self.logger.log(
            "INFO",
            f"Copied {len(lines)} output lines ({', '.join(copied_via)}) -> {out_file}",
        )

    def _execute_command(self, label: str, argv: List[str]) -> bool:
        """Run one child command synchronously inside the current worker."""
        self._append_output(f"=== {label} ===")
        self._append_output(f"$ {' '.join(argv)}")
        self.logger.log("INFO", f"START {label}")
        rc = 1
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(self.project_root),
                env=self._child_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self.state_lock:
                self.active_procs.append(proc)

            if proc.stdout is not None:
                buf: List[str] = []
                while True:
                    ch = proc.stdout.read(1)
                    if ch == "":
                        if buf:
                            self._ingest_child_chunk("".join(buf))
                        break
                    if ch == "\n":
                        self._ingest_child_chunk("".join(buf))
                        buf.clear()
                    else:
                        buf.append(ch)
            rc = proc.wait()
        except Exception as exc:
            err = f"{label} failed: {exc}"
            self._append_output(f"[ERROR] {err}")
            with self.state_lock:
                self.last_error = err
                self.last_status = f"error: {label}"
            self.logger.log("ERROR", err)
            return False
        finally:
            with self.state_lock:
                self.active_procs = [p for p in self.active_procs if p.poll() is None]

        if rc == 0:
            with self.state_lock:
                self.last_status = f"ok: {label}"
            self.logger.log("INFO", f"DONE {label} (rc=0)")
            self._append_output("")
            return True

        err = f"{label} exited with code {rc}"
        with self.state_lock:
            self.last_error = err
            self.last_status = f"error: {label} (rc={rc})"
        self.logger.log("ERROR", err)
        self._append_output("")
        return False

    def start_command(self, label: str, argv: List[str], needs_gpu: bool) -> None:
        if needs_gpu and not self._has_active_gpu_lease():
            msg = f"Blocked {label}: probe first (Shift+P)."
            with self.state_lock:
                self.last_error = msg
                self.last_status = "blocked (no lease)"
            self.logger.log("WARN", msg)
            return

        self._start_worker(label, lambda: self._execute_command(label, argv))

    def start_all_runs_sequentially(self) -> None:
        """Train every configured run for the currently selected model, in order."""
        if not self._has_active_gpu_lease():
            msg = "Blocked train-all: probe first (Shift+P)."
            with self.state_lock:
                self.last_error = msg
                self.last_status = "blocked (no lease)"
            self.logger.log("WARN", msg)
            return

        model = MODELS[self.model_idx]
        smoke = self.smoke_mode
        py = sys.executable
        run_names = [name for name, _ in RUN_SPECS]

        def _sequence_job() -> None:
            self.logger.log(
                "INFO",
                f"Sequential training started: model={model}, runs={len(run_names)}, "
                f"mode={'SMOKE' if smoke else 'REAL'}.",
            )
            self._append_output(
                f"=== SEQUENTIAL TRAINING: {model} ({'SMOKE' if smoke else 'REAL'}) ==="
            )
            for index, run_name in enumerate(run_names, start=1):
                cfg = self.project_root / "configs" / model / f"{run_name}.yaml"
                label = f"train {model}/{run_name} [{index}/{len(run_names)}]"
                if not cfg.is_file():
                    err = f"Missing config for sequential run: {cfg}"
                    self._append_output(f"[ERROR] {err}")
                    with self.state_lock:
                        self.last_error = err
                        self.last_status = "sequential training stopped (missing config)"
                    self.logger.log("ERROR", err)
                    return

                argv = [
                    py, "scripts/train.py", "--config", str(cfg),
                    "--mig-lease", str(self.lease_path),
                ]
                if smoke:
                    argv.append("--smoke")
                if not self._execute_command(label, argv):
                    self._append_output(
                        f"[SEQUENCE STOPPED] {run_name} failed; later runs were not started."
                    )
                    self.logger.log(
                        "ERROR",
                        f"Sequential training stopped at {run_name}; remaining runs skipped.",
                    )
                    return

            with self.state_lock:
                self.last_status = f"sequential training complete: {model}"
                self.last_error = ""
            self.logger.log("INFO", f"Sequential training completed: model={model}.")
            self._append_output(f"=== ALL {len(run_names)} RUNS COMPLETED: {model} ===")

        self._start_worker(f"train all {model}", _sequence_job)

    def _current_config_path(self) -> Path:
        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]
        return self.project_root / "configs" / model / f"{run_name}.yaml"

    def _build_action_argv(self, key: str) -> Optional[Tuple[str, List[str], bool]]:
        py = sys.executable
        cfg = str(self._current_config_path())
        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]

        if key == "V":
            return ("verify_data", [py, "scripts/verify_data.py"], False)
        if key == "T":
            argv = [py, "scripts/train.py", "--config", cfg, "--mig-lease", str(self.lease_path)]
            if self.smoke_mode:
                argv.append("--smoke")
            return (f"train {model}/{run_name}", argv, True)
        if key == "E":
            return (
                f"eval_test {model}/{run_name}",
                [py, "scripts/eval_test.py", "--config", cfg, "--mig-lease", str(self.lease_path)],
                True,
            )
        if key == "B":
            return (
                f"bench_stream {model}",
                [py, "scripts/bench_stream.py", "--model", model, "--skip-missing"],
                True,
            )
        if key == "X":
            return ("export_tables", [py, "scripts/export_tables.py"], False)
        return None

    def _init_colors(self) -> Dict[str, int]:
        colors = {
            "title": 0,
            "ok": 0,
            "warn": 0,
            "err": 0,
            "dim": 0,
            "accent": 0,
            "sel": 0,
        }
        if not curses.has_colors():
            return colors
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
            curses.init_pair(5, curses.COLOR_WHITE, -1)
            curses.init_pair(6, curses.COLOR_MAGENTA, -1)
            colors["title"] = curses.color_pair(1) | curses.A_BOLD
            colors["ok"] = curses.color_pair(2) | curses.A_BOLD
            colors["warn"] = curses.color_pair(3) | curses.A_BOLD
            colors["err"] = curses.color_pair(4) | curses.A_BOLD
            colors["dim"] = curses.color_pair(5) | curses.A_DIM
            colors["accent"] = curses.color_pair(6) | curses.A_BOLD
            colors["sel"] = curses.color_pair(2) | curses.A_REVERSE
        except curses.error:
            pass
        return colors

    def _safe_addstr(self, stdscr: Any, y: int, x: int, text: str, attr: int = 0) -> None:
        h, w = stdscr.getmaxyx()
        if y < 0 or y >= h or x >= w:
            return
        clipped = _sanitize_terminal_text(text)[: max(0, w - x - 1)]
        if not clipped:
            return
        try:
            stdscr.addstr(y, x, clipped, attr)
        except curses.error:
            pass

    def _draw_wrapped_lines(
        self,
        stdscr: Any,
        y: int,
        x: int,
        max_rows: int,
        width: int,
        lines: List[str],
        attr: int = 0,
    ) -> int:
        row = y
        for line in lines:
            for chunk in _wrap_text(line, width):
                if row >= y + max_rows:
                    return row
                self._safe_addstr(stdscr, row, x, chunk, attr)
                row += 1
        return row

    def _draw_box(
        self, stdscr: Any, y: int, x: int, h: int, w: int, title: str, attr: int = 0
    ) -> None:
        if h < 3 or w < 4:
            return
        self._safe_addstr(stdscr, y, x, "+" + "-" * (w - 2) + "+", attr)
        for row in range(y + 1, y + h - 1):
            self._safe_addstr(stdscr, row, x, "|", attr)
            self._safe_addstr(stdscr, row, x + w - 1, "|", attr)
        self._safe_addstr(stdscr, y + h - 1, x, "+" + "-" * (w - 2) + "+", attr)
        if title:
            self._safe_addstr(stdscr, y, x + 2, f" {title} ", attr)

    def _draw_pane_lines(
        self,
        stdscr: Any,
        y: int,
        x: int,
        h: int,
        w: int,
        lines: List[str],
        scroll_from_bottom: int,
        colors: Dict[str, int],
    ) -> Tuple[int, int]:
        """Word-wrap lines and draw pinned to bottom when scroll_from_bottom == 0."""
        inner_h = max(0, h - 2)
        inner_w = max(1, w - 3)
        if inner_h == 0:
            return 0, 0

        wrapped: List[Tuple[str, int]] = []
        for ln in lines:
            attr = colors["dim"]
            if "[ERROR]" in ln or "ERROR:" in ln:
                attr = colors["err"]
            elif "[WARN]" in ln or "Blocked" in ln:
                attr = colors["warn"]
            elif "[PROBE]" in ln or "[MEM]" in ln or "LOCKED" in ln or "DONE" in ln:
                attr = colors["ok"]
            for chunk in _wrap_text(ln, inner_w):
                wrapped.append((chunk, attr))

        total = len(wrapped)
        max_scroll = max(0, total - inner_h)
        clamped = min(max(0, scroll_from_bottom), max_scroll)
        end = total - clamped
        start = max(0, end - inner_h)
        visible = wrapped[start:end]

        for i, (chunk, attr) in enumerate(visible):
            self._safe_addstr(stdscr, y + 1 + i, x + 2, chunk, attr)

        return clamped, max_scroll

    def _draw(self, stdscr: Any, colors: Dict[str, int]) -> None:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        if h < 20 or w < 64:
            self._draw_wrapped_lines(
                stdscr,
                0,
                0,
                h,
                max(1, w - 1),
                [f"Terminal too small ({w}x{h}; min 64x20)."],
                colors["warn"],
            )
            stdscr.refresh()
            return

        with self.state_lock:
            uuid_val = self.lease_data.get(
                "selected_uuid", os.environ.get("CUDA_VISIBLE_DEVICES", "NONE")
            )
            locked = self.probe_locked
            status = self.last_status
            err = self.last_error
            busy = self.busy_label
            mem_summary = self.mem_summary
            verbose = self.verbose_output

        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]
        mode_text = "SMOKE (1ep)" if self.smoke_mode else "REAL RUN"
        out_mode = "VERBOSE" if verbose else "COMPACT"

        header_w = max(1, w - 4)
        header_lines = [
            f"{'LOCKED' if locked else 'READY'} | {uuid_val} | "
            f"{model}/{run_name} | {mode_text} | {out_mode} | #{self.session_id}",
            f"{status}" + (f" | ERR: {err}" if err else ""),
            f"GPU Mem: {mem_summary}",
        ]
        wrapped_header: List[str] = []
        for hl in header_lines:
            wrapped_header.extend(_wrap_text(hl, header_w))
        header_h = max(5, min(7, len(wrapped_header) + 2))

        self._draw_box(stdscr, 0, 0, header_h, w, "PNAUO", colors["title"])
        row = 1
        for chunk in wrapped_header[: header_h - 2]:
            attr = colors["ok"]
            if "ERR:" in chunk or "error" in status or "failed" in status or "blocked" in status:
                attr = colors["err"]
            elif chunk.startswith("GPU Mem:"):
                attr = (
                    colors["warn"]
                    if "unavailable" in mem_summary
                    or "error" in mem_summary
                    or "no lease" in mem_summary
                    else colors["accent"]
                )
            elif chunk.startswith("READY"):
                attr = colors["warn"]
            self._safe_addstr(stdscr, row, 2, chunk, attr)
            row += 1

        body_y = header_h
        body_h = h - body_y
        left_w = min(24, max(20, w // 5))
        right_x = left_w
        right_w = w - right_x
        left_inner_w = max(1, left_w - 4)

        self._draw_box(stdscr, body_y, 0, body_h, left_w, "CTRL", colors["title"])
        r = body_y + 1
        bottom_limit = body_y + body_h - 1

        r = self._draw_wrapped_lines(
            stdscr, r, 2, bottom_limit - r, left_inner_w + 1, ["Model"], colors["dim"]
        )
        for i, label in enumerate(MODEL_LABELS):
            if r >= bottom_limit:
                break
            attr = colors["sel"] if i == self.model_idx else 0
            r = self._draw_wrapped_lines(
                stdscr, r, 3, bottom_limit - r, left_inner_w, [f"{i + 1}:{label}"], attr
            )

        r += 1
        if r < bottom_limit:
            r = self._draw_wrapped_lines(
                stdscr, r, 2, bottom_limit - r, left_inner_w + 1, ["Run"], colors["dim"]
            )
        for i, (_, desc) in enumerate(RUN_SPECS):
            if r >= bottom_limit:
                break
            attr = colors["sel"] if i == self.run_idx else 0
            r = self._draw_wrapped_lines(
                stdscr, r, 3, bottom_limit - r, left_inner_w, [f"{RUN_KEYS[i]}:{desc}"], attr
            )

        r += 1
        if r < bottom_limit:
            r = self._draw_wrapped_lines(
                stdscr, r, 2, bottom_limit - r, left_inner_w + 1, ["Shift+"], colors["dim"]
            )
        probe_line = "P:Probe [LOCK]" if locked else "P:Probe"
        cmd_lines = [
            (probe_line, colors["ok"] if locked else colors["warn"]),
            ("M:GPU Mem", colors["accent"]),
            (f"O:{'Verb' if verbose else 'Comp'}", colors["accent"]),
            (f"S:{'Smoke' if self.smoke_mode else 'Real'}", colors["accent"]),
            ("V:Verify", 0),
            ("T:Train", 0),
            ("L:Train ALL", colors["accent"]),
            ("E:Eval", 0),
            ("B:Bench", 0),
            ("X:Export", 0),
            ("K:Kill" + ("*" if busy else ""), colors["warn"] if busy else colors["dim"]),
            ("R:Restart", colors["warn"]),
            ("A:Clr Act", 0),
            ("C:Clr Out", 0),
            ("Y:Copy Out", 0),
            ("Q:Quit", colors["dim"]),
        ]
        for text, attr in cmd_lines:
            if r >= bottom_limit:
                break
            r = self._draw_wrapped_lines(stdscr, r, 3, bottom_limit - r, left_inner_w, [text], attr)

        log_h = max(7, body_h // 3)
        out_h = max(8, body_h - log_h)

        log_lines = self.logger.buffer.snapshot()
        out_lines = self.output_buf.snapshot()

        log_auto = "AUTO" if self.actions_scroll == 0 else f"-{self.actions_scroll}"
        out_auto = "AUTO" if self.output_scroll == 0 else f"-{self.output_scroll}"

        self._draw_box(
            stdscr,
            body_y,
            right_x,
            log_h,
            right_w,
            f"ACTIONS [-/+ {log_auto}]",
            colors["title"],
        )
        self.actions_scroll, self._actions_max_scroll = self._draw_pane_lines(
            stdscr, body_y, right_x, log_h, right_w, log_lines, self.actions_scroll, colors
        )

        self._draw_box(
            stdscr,
            body_y + log_h,
            right_x,
            out_h,
            right_w,
            f"OUTPUT [{out_mode} Up/Dn {out_auto}]",
            colors["title"],
        )
        self.output_scroll, self._output_max_scroll = self._draw_pane_lines(
            stdscr,
            body_y + log_h,
            right_x,
            out_h,
            right_w,
            out_lines,
            self.output_scroll,
            colors,
        )

        stdscr.refresh()

    def _curses_loop(self, stdscr: Any) -> None:
        curses.curs_set(0)
        stdscr.keypad(True)
        stdscr.nodelay(False)
        stdscr.timeout(200)
        colors = self._init_colors()

        while True:
            self._draw(stdscr, colors)
            ch = stdscr.getch()
            if ch == -1:
                continue

            if ch == ord("1"):
                self.model_idx = 0
            elif ch == ord("2"):
                self.model_idx = 1
            elif ch in (ord(k) for k in RUN_KEYS):
                self.run_idx = RUN_KEYS.index(chr(ch))
            elif ch == ord("-"):
                self.actions_scroll = min(self._actions_max_scroll, self.actions_scroll + 3)
            elif ch in (ord("+"), ord("=")):
                self.actions_scroll = max(0, self.actions_scroll - 3)
            elif ch == curses.KEY_UP:
                self.output_scroll = min(self._output_max_scroll, self.output_scroll + 5)
            elif ch == curses.KEY_DOWN:
                self.output_scroll = max(0, self.output_scroll - 5)
            elif ch == ord("P"):
                self.start_one_shot_probe()
            elif ch == ord("M"):
                self.start_selected_mem_check()
            elif ch == ord("O"):
                with self.state_lock:
                    self.verbose_output = not self.verbose_output
                    mode_name = "VERBOSE" if self.verbose_output else "COMPACT"
                self.logger.log("INFO", f"Output mode switched to {mode_name}.")
            elif ch == ord("S"):
                self.smoke_mode = not self.smoke_mode
                mode_name = "SMOKE (1ep)" if self.smoke_mode else "REAL RUN"
                self.logger.log("INFO", f"Execution mode switched to {mode_name}.")
            elif ch == ord("L"):
                self.start_all_runs_sequentially()
            elif ch == ord("K"):
                self.terminate_all_children()
            elif ch == ord("A"):
                self.logger.buffer.clear()
                self.actions_scroll = 0
                self.transcript.record("UI", "Actions pane cleared in TUI (transcript preserved).")
            elif ch == ord("C"):
                self.output_buf.clear()
                self.output_scroll = 0
                self.transcript.record("UI", "Output pane cleared in TUI (transcript preserved).")
            elif ch == ord("Y"):
                self.copy_output_pane()
            elif ch == ord("R"):
                self.logger.log("INFO", "Session restart requested by user.")
                self.restart_requested = True
                return
            elif ch == ord("Q"):
                self.logger.log("INFO", "Clean quit requested by user.")
                return
            else:
                key = chr(ch) if 0 <= ch < 256 else ""
                spec = self._build_action_argv(key)
                if spec is not None:
                    label, argv, needs_gpu = spec
                    self.start_command(label, argv, needs_gpu)

    def run(self) -> int:
        try:
            self.try_load_existing_lease()
            curses.wrapper(self._curses_loop)
        except KeyboardInterrupt:
            with self.state_lock:
                self.last_error = "KeyboardInterrupt in TUI"
            self.logger.log("WARN", self.last_error)
        except Exception as exc:
            with self.state_lock:
                self.last_error = f"Unhandled TUI error: {exc}"
            self.logger.log("ERROR", self.last_error)
            raise
        finally:
            self.terminate_all_children()
            self.archive_and_erase_lease(
                reason="session_restart" if self.restart_requested else "session_exit"
            )
            self.transcript.write_raw(
                f"=== SESSION END id={self.session_id} utc={_utc_iso()} "
                f"restart={self.restart_requested} last_error={self.last_error or 'none'} ==="
            )

        if self.restart_requested:
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--lease-path",
                str(self.lease_path),
                "--log-path",
                str(self.log_path),
                "--sessions-dir",
                str(self.sessions_dir),
                "--min-free-gb",
                str(self.min_free_gb),
                "--no-reuse-lease",
                "--uuids",
                *self.mig_uuids,
            ]
            self.logger.log("INFO", f"Exec-ing fresh TUI process: {' '.join(argv)}")
            os.execv(sys.executable, argv)

        return 1 if self.last_error else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="PNAUO TUI orchestrator.")
    parser.add_argument("--lease-path", type=Path, default=Path("cache/mig_session.json"))
    parser.add_argument("--log-path", type=Path, default=Path("runs/tui_orchestrator.log"))
    parser.add_argument("--sessions-dir", type=Path, default=Path("runs/sessions"))
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_DEFAULT)
    parser.add_argument("--uuids", nargs="+", default=list(DEFAULT_MIG_UUIDS))
    parser.add_argument(
        "--no-reuse-lease",
        action="store_true",
        help="Force a fresh single MIG probe via Shift+P instead of reusing an existing lease file.",
    )
    args = parser.parse_args()

    orch = TuiOrchestrator(
        project_root=ROOT,
        lease_path=args.lease_path,
        log_path=args.log_path,
        sessions_dir=args.sessions_dir,
        min_free_gb=args.min_free_gb,
        mig_uuids=args.uuids,
        allow_reuse_lease=not args.no_reuse_lease,
    )
    sys.exit(orch.run())


if __name__ == "__main__":
    main()