## Clarifications & Replication Notes

This document records the undocumented assumptions, pre-existing artifacts, and environment-specific constraints behind the PNAUO training, evaluation, streaming benchmark, and TUI orchestration workflow. Anyone replicating this repository should review these items before running experiments.

### 1. Pre-Processed Datasets & Layout Assumptions
* **Pre-extracted frames and labels:** PersonPath22 (PP22) and UA-DETRAC (UAD) are expected to already be converted from raw videos/sequences into individual image frames with matching normalized YOLO-format `.txt` label files. The scripts in this repo do not perform video decoding, frame extraction, or label conversion.
* **Sequence naming & leakage checks:** Sequence-level split verification expects PP22 stems to follow the `uid_vid_<seq>_<frame>` convention (and UAD stems to include `mvi_<seq>` identifiers). If you regenerate or rename files, split-overlap checks may misclassify sequences unless the parser is adjusted.
* **Directory & YAML expectations:** Training, routing, and evaluation assume the `data/` tree (`PP22/`, `UAD/`, `UADspecialist/`, and expected YAMLs) and `configs/<model>/<run>.yaml` files are already in place before launching the TUI.

### 2. Container & MIG Probing Assumptions
* **Hardware-specific MIG UUIDs & thresholds:** The MIG probing and selection logic targets a specific H100 Docker/Guacamole environment with a fixed set of 3 MIG UUIDs and a minimum free-VRAM gate (3.0 GB). Replicators on standard GPUs, different MIG partitions, Slurm/Kubernetes schedulers, or multi-node setups will need to replace or bypass the probe/lease mechanism.
* **Single-probe / session-restart behavior:** The TUI enforces a one-shot probe per session (`LOCKED` after probing or lease reuse) and uses process-group termination plus `os.execv` session restart (`Shift+R`) to avoid repeated probing that can wedge driver/GPU state in this container. On other systems, this constraint may be unnecessary or may interact differently with job managers.
* **Lease lifecycle & backups:** Active GPU binding is coordinated via a session lease file (`cache/mig_session.json`), which is archived with a UTC timestamp on restart or exit. Concurrent users or multiple TUIs sharing the same project directory will collide on this lease and log file.

### 3. Critical TUI Execution Constraints
* **Interactive `curses` requirement:** `scripts/tui.py` requires a real interactive TTY with enough rows/columns to draw its split panes (e.g., inside a Guacamole desktop terminal). It is not suitable for non-interactive CI, backgrounded cron jobs, or piped shells; use the underlying scripts directly in headless environments.
* **Child-script output & progress formatting:** Because the TUI streams child stdout/stderr into the Output pane, scripts that rely on ANSI cursor rewrites or interactive prompts can appear noisy or stall.
* **Hardcoded run/model targets & relative paths:** The TUI assumes fixed model/run keys and invokes scripts relative to the project root, so launching from another working directory or renaming configs/checkpoints will cause command failures.
* **Workspace artifacts & archiving:** Training states, checkpoints, logs, and exported tables live under `runs/`, `cache/`, and `exports/`. Replicators should confirm whether those paths are ignored or archived externally before starting long runs so intermediate files do not pollute tracked state.