# Pay No Attention to the Unlabelled Objects

Source-aware classification loss masking experiments for **YOLO11s** and **YOLO26s** across disjoint, partially labeled pedestrian (**PersonPath22**) and vehicle (**UA-DETRAC**) datasets.

## Scope & Protocol

- **Models:** `yolo11s` (single-head) and `yolo26s` (dual-head end-to-end)
- **Masking sweep:** $\alpha \in \{0.0, 0.25, 0.5, 1.0\}$ on the unified 2-class schema (`0: person`, `1: vehicle`)
- **Specialist baselines:**
  - `PP22` (`nc: 1`, `0: person`)
  - `UADspecialist` (`nc: 1`, `0: vehicle`, cloned/remapped from `UAD`)
- **Training defaults:** 30 epochs, `imgsz=640`, `amp=True`, `optimizer=AdamW`, `seed=42`, `mosaic=0.5`, `close_mosaic=5`, `mixup=0.0`, `copy_paste=0.0`, `patience=0`

## Repository Layout

```text
PNAUO/
├── .gitignore
├── README.md
├── configs/
│   ├── base.yaml
│   ├── yolo11s/
│   └── yolo26s/
├── data/                 # Gitignored dataset root (contents of PNAUO archive)
│   ├── pnauo.yaml        # path: ., nc: 2 (0: person, 1: vehicle)
│   ├── PP22/             # labels = 0
│   ├── UAD/              # unified view, labels = 1
│   └── UADspecialist/    # specialist view, labels = 0
├── src/                  # Config, routing, loss masking, validator, resume, bench
├── scripts/              # Data verification, training, eval, streaming, exports
├── notebooks/            # Read-only comparison & plotting notebooks
├── cache/                # Gitignored resolved YAMLs & temp artifacts
└── runs/                 # Gitignored checkpoints, logs & metrics
