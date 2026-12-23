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
    Actions: Shift+P (probe), Shift+S (smoke/real run), Shift+V (verify),
             Shift+T (train), Shift+E (eval), Shift+B (bench),
             Shift+X (export), Shift+K (kill), Shift+R (restart),
             Shift+C (clear output), Shift+Q (quit)
    Scroll : Actions Log -> '-' (up), '+' / '=' (down)
             Output      -> Up Arrow (up), Down Arrow (down)
             Autoscroll is active whenever a pane is at the bottom (offset 0).
- On exit: archives cache/mig_session.json with a UTC timestamp backup.
- On restart (Shift+R): kills active child processes/process groups, archives
  the lease, logs the event, and execs a fresh TUI process.
"""

from __future__ import annotations

import argparse
import curses
import json
import os
import signal
import subprocess
import sys
import threading
import time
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
    "YOLO11s (single-head baseline)",
    "YOLO26s (dual-head target)",
)

RUN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("expert_pp22", "PP22 Specialist (person only)"),
    ("expert_uad", "UAD Specialist (vehicle only)"),
    ("unified_alpha_0.0", "Unified ?=0.0 (hard mask)"),
    ("unified_alpha_0.25", "Unified ?=0.25 (soft mask)"),
    ("unified_alpha_0.5", "Unified ?=0.5 (half mask)"),
    ("unified_alpha_1.0", "Unified ?=1.0 (unmasked)"),
)
RUN_KEYS: Tuple[str, ...] = ("a", "b", "c", "d", "e", "f")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RingBuffer:
    def __init__(self, maxlen: int = 4000) -> None:
        self.lines: Deque[str] = deque(maxlen=maxlen)
        self.lock = threading.Lock()

    def append(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)

    def clear(self) -> None:
        with self.lock:
            self.lines.clear()

    def snapshot(self) -> List[str]:
        with self.lock:
            return list(self.lines)


class OrchestratorLogger:
    def __init__(self, log_path: Path, maxlen: int = 2000) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.buffer = RingBuffer(maxlen=maxlen)
        self.file_lock = threading.Lock()

    def log(self, level: str, msg: str) -> None:
        line = f"[{_utc_iso()}] [{level}] {msg}"
        self.buffer.append(line)
        with self.file_lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()


class TuiOrchestrator:
    def __init__(
        self,
        project_root: Path,
        lease_path: Path,
        log_path: Path,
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
        self.min_free_gb = float(min_free_gb)
        self.mig_uuids = list(mig_uuids or DEFAULT_MIG_UUIDS)
        self.allow_reuse_lease = bool(allow_reuse_lease)
        self.keep_backups = int(keep_backups)

        self.logger = OrchestratorLogger(self.log_path)
        self.output_buf = RingBuffer(maxlen=6000)

        self.state_lock = threading.Lock()
        self.active_procs: List[subprocess.Popen[Any]] = []
        self.worker_thread: Optional[threading.Thread] = None
        self.busy_label: Optional[str] = None

        self.lease_data: Dict[str, Any] = {}
        self.probe_locked: bool = False
        self.last_error: str = ""
        self.last_status: str = "ready ? press Shift+P to probe MIG"
        self.restart_requested: bool = False

        self.model_idx: int = 0
        self.run_idx: int = 0
        self.smoke_mode: bool = False  # False = REAL RUN (config), True = SMOKE (1 epoch)

        # Scroll offsets from bottom (0 = pinned / autoscrolling)
        self.actions_scroll: int = 0
        self.output_scroll: int = 0
        self._actions_max_scroll: int = 0
        self._output_max_scroll: int = 0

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
            uuid = loaded.get("selected_uuid") or loaded.get("uuid")
            if uuid:
                self.lease_data = loaded
                self.probe_locked = True
                os.environ["CUDA_VISIBLE_DEVICES"] = str(uuid)
                self.last_status = f"lease loaded ({uuid}) ? probe LOCKED"
                self.logger.log("INFO", f"Reused existing MIG lease (probe locked): {uuid}")
        except Exception as exc:
            self.last_error = f"Corrupt lease ignored: {exc}"
            self.logger.log("WARN", self.last_error)

    def _is_busy(self) -> bool:
        with self.state_lock:
            return self.worker_thread is not None and self.worker_thread.is_alive()

    def _start_worker(self, label: str, target: Any) -> bool:
        if self._is_busy():
            msg = f"Busy ({self.busy_label}). Press Shift+K to stop active job first."
            with self.state_lock:
                self.last_error = msg
            self.logger.log("WARN", msg)
            return False

        def _runner() -> None:
            with self.state_lock:
                self.busy_label = label
                self.last_status = f"running: {label}"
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
                msg = "MIG probe is LOCKED for this session. Use Shift+R to restart session."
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
                    self.last_status = f"probe LOCKED -> {sel.uuid}"
                self.logger.log(
                    "INFO",
                    f"Selected {sel.uuid} ({sel.free_gb:.2f} GB free). Probe is now LOCKED.",
                )
            except Exception as exc:
                err = f"MIG probe failed: {exc}"
                with self.state_lock:
                    self.last_error = err
                    self.last_status = "probe failed"
                self.logger.log("ERROR", err)

        self._start_worker("probe_mig", _probe_job)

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
            uuid = self.lease_data.get("selected_uuid") or env.get("CUDA_VISIBLE_DEVICES")
        if uuid:
            env["CUDA_VISIBLE_DEVICES"] = str(uuid)
        env["PNAUO_MIG_LEASE"] = str(self.lease_path)
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def start_command(self, label: str, argv: List[str], needs_gpu: bool) -> None:
        if needs_gpu and not self._has_active_gpu_lease():
            msg = f"Blocked {label}: probe MIG first with Shift+P."
            with self.state_lock:
                self.last_error = msg
                self.last_status = "blocked (no MIG lease)"
            self.logger.log("WARN", msg)
            return

        def _cmd_job() -> None:
            self.output_buf.append(f"=== {label} ===")
            self.output_buf.append(f"$ {' '.join(argv)}")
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
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\r\n")
                        if line:
                            self.output_buf.append(line)
                rc = proc.wait()
            except Exception as exc:
                err = f"{label} failed: {exc}"
                self.output_buf.append(f"[ERROR] {err}")
                with self.state_lock:
                    self.last_error = err
                    self.last_status = f"error: {label}"
                self.logger.log("ERROR", err)
                return
            finally:
                with self.state_lock:
                    self.active_procs = [p for p in self.active_procs if p.poll() is None]

            if rc == 0:
                with self.state_lock:
                    self.last_status = f"ok: {label}"
                self.logger.log("INFO", f"DONE {label} (rc=0)")
            else:
                err = f"{label} exited with code {rc}"
                with self.state_lock:
                    self.last_error = err
                    self.last_status = f"error: {label} (rc={rc})"
                self.logger.log("ERROR", err)

        self._start_worker(label, _cmd_job)

    def _current_config_path(self) -> Path:
        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]
        return self.project_root / "configs" / model / f"{run_name}.yaml"

    def _build_action_argv(self, key: str) -> Optional[Tuple[str, List[str], bool]]:
        """Return (label, argv, requires_gpu_lease) for Shift-mapped script keys."""
        py = sys.executable
        cfg = str(self._current_config_path())
        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]

        if key == "V":
            return ("verify_data", [py, "scripts/verify_data.py"], False)
        if key == "T":
            argv = [py, "scripts/train.py", "--config", cfg, "--mig-lease", str(self.lease_path)]
            if self.smoke_mode:
                argv.extend(["--epochs", "1"])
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
        clipped = text[: max(0, w - x - 1)]
        if not clipped:
            return
        try:
            stdscr.addstr(y, x, clipped, attr)
        except curses.error:
            pass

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
        """Draw lines pinned to bottom when scroll_from_bottom == 0. Returns (clamped_scroll, max_scroll)."""
        inner_h = max(0, h - 2)
        if inner_h == 0:
            return 0, 0
        total = len(lines)
        max_scroll = max(0, total - inner_h)
        clamped = min(max(0, scroll_from_bottom), max_scroll)
        end = total - clamped
        start = max(0, end - inner_h)
        visible = lines[start:end]

        for i, ln in enumerate(visible):
            attr = colors["dim"]
            if "[ERROR]" in ln or "ERROR:" in ln:
                attr = colors["err"]
            elif "[WARN]" in ln or "Blocked" in ln:
                attr = colors["warn"]
            elif "[PROBE]" in ln or "LOCKED" in ln or "DONE" in ln:
                attr = colors["ok"]
            self._safe_addstr(stdscr, y + 1 + i, x + 2, ln, attr)

        return clamped, max_scroll

    def _draw(self, stdscr: Any, colors: Dict[str, int]) -> None:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        if h < 22 or w < 84:
            self._safe_addstr(stdscr, 0, 0, "Terminal too small (min 84x22).", colors["warn"])
            stdscr.refresh()
            return

        with self.state_lock:
            uuid = self.lease_data.get(
                "selected_uuid", os.environ.get("CUDA_VISIBLE_DEVICES", "NONE")
            )
            free_gb = self.lease_data.get("free_gb", "-")
            total_gb = self.lease_data.get("total_gb", "-")
            locked = self.probe_locked
            status = self.last_status
            err = self.last_error
            busy = self.busy_label

        model = MODELS[self.model_idx]
        run_name = RUN_SPECS[self.run_idx][0]
        mode_text = "SMOKE (1 epoch)" if self.smoke_mode else "REAL RUN (config)"

        # Header
        self._draw_box(stdscr, 0, 0, 4, w, "PNAUO EXPERIMENT CONSOLE", colors["title"])
        badge = "LOCKED" if locked else "READY"
        badge_attr = colors["ok"] if locked else colors["warn"]
        self._safe_addstr(stdscr, 1, 2, "MIG Probe: ", colors["dim"])
        self._safe_addstr(stdscr, 1, 13, badge, badge_attr)
        self._safe_addstr(
            stdscr,
            1,
            21,
            f"GPU={uuid}  VRAM={free_gb}/{total_gb}GB  Active={model}/{run_name}  Mode={mode_text}",
        )
        st_attr = (
            colors["err"]
            if ("error" in status or "failed" in status or "blocked" in status)
            else colors["ok"]
        )
        self._safe_addstr(stdscr, 2, 2, f"Status: {status}", st_attr)
        if err:
            self._safe_addstr(stdscr, 2, max(2, w // 2), f"Error: {err}", colors["err"])

        # Left column: Dedicated Models, Runs, and Shift-mapped Actions
        body_y = 4
        body_h = h - body_y
        left_w = min(44, max(36, w // 3))
        right_x = left_w
        right_w = w - right_x

        self._draw_box(stdscr, body_y, 0, body_h, left_w, "CONTROLS", colors["title"])
        r = body_y + 1

        self._safe_addstr(stdscr, r, 2, "Models (1 / 2):", colors["dim"])
        r += 1
        for i, label in enumerate(MODEL_LABELS):
            attr = colors["sel"] if i == self.model_idx else 0
            self._safe_addstr(stdscr, r, 3, f"[{i + 1}] {label}", attr)
            r += 1

        r += 1
        self._safe_addstr(stdscr, r, 2, "Run Configs (a - f):", colors["dim"])
        r += 1
        for i, (_, desc) in enumerate(RUN_SPECS):
            attr = colors["sel"] if i == self.run_idx else 0
            self._safe_addstr(stdscr, r, 3, f"[{RUN_KEYS[i]}] {desc}", attr)
            r += 1

        r += 1
        self._safe_addstr(stdscr, r, 2, "Commands (Shift + key):", colors["dim"])
        r += 1
        probe_line = "Shift+P : Probe MIG (LOCKED)" if locked else "Shift+P : Probe MIG (once)"
        cmd_lines = [
            (probe_line, colors["ok"] if locked else colors["warn"]),
            (f"Shift+S : Mode -> {mode_text}", colors["accent"]),
            ("Shift+V : Verify Dataset", 0),
            ("Shift+T : Train Selected", 0),
            ("Shift+E : Eval Test Selected", 0),
            ("Shift+B : Stream Bench (30 FPS)", 0),
            ("Shift+X : Export Tables", 0),
            ("Shift+K : Kill Active Job", colors["warn"] if busy else colors["dim"]),
            ("Shift+R : Restart Session", colors["warn"]),
            ("Shift+C : Clear Output Pane", 0),
            ("Shift+Q : Quit & Backup Lease", colors["dim"]),
        ]
        for text, attr in cmd_lines:
            if r >= body_y + body_h - 1:
                break
            self._safe_addstr(stdscr, r, 3, text, attr)
            r += 1

        # Right column: Actions Log (top) + Output (bottom)
        log_h = max(7, body_h // 3)
        out_h = max(8, body_h - log_h)

        log_lines = self.logger.buffer.snapshot()
        out_lines = self.output_buf.snapshot()

        log_auto = "AUTO" if self.actions_scroll == 0 else f"PAUSED (-{self.actions_scroll})"
        out_auto = "AUTO" if self.output_scroll == 0 else f"PAUSED (-{self.output_scroll})"

        self._draw_box(
            stdscr,
            body_y,
            right_x,
            log_h,
            right_w,
            f"ACTIONS LOG  [- up / + down | {log_auto}]",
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
            f"OUTPUT  [Up/Down arrow | {out_auto}]",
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

            # Model & Run selection (lowercase / digits)
            if ch == ord("1"):
                self.model_idx = 0
            elif ch == ord("2"):
                self.model_idx = 1
            elif ch in (ord(k) for k in RUN_KEYS):
                self.run_idx = RUN_KEYS.index(chr(ch))

            # Actions Log scrolling (- up, + / = down)
            elif ch == ord("-"):
                self.actions_scroll = min(self._actions_max_scroll, self.actions_scroll + 3)
            elif ch in (ord("+"), ord("=")):
                self.actions_scroll = max(0, self.actions_scroll - 3)

            # Output pane scrolling (Up / Down arrows)
            elif ch == curses.KEY_UP:
                self.output_scroll = min(self._output_max_scroll, self.output_scroll + 5)
            elif ch == curses.KEY_DOWN:
                self.output_scroll = max(0, self.output_scroll - 5)

            # Shift-mapped Session & Command actions
            elif ch == ord("P"):
                self.start_one_shot_probe()
            elif ch == ord("S"):
                self.smoke_mode = not self.smoke_mode
                mode_name = "SMOKE (1 epoch)" if self.smoke_mode else "REAL RUN (config)"
                self.logger.log("INFO", f"Execution mode switched to {mode_name}.")
            elif ch == ord("K"):
                self.terminate_all_children()
            elif ch == ord("C"):
                self.output_buf.clear()
                self.output_scroll = 0
                self.logger.log("INFO", "Output pane cleared.")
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

        if self.restart_requested:
            argv = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--lease-path",
                str(self.lease_path),
                "--log-path",
                str(self.log_path),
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
        min_free_gb=args.min_free_gb,
        mig_uuids=args.uuids,
        allow_reuse_lease=not args.no_reuse_lease,
    )
    sys.exit(orch.run())


if __name__ == "__main__":
    main()