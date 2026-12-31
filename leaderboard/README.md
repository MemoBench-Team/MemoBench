# MemoBench Leaderboard

Aggregate per-model evaluation results into a ranked leaderboard table.

## Metrics

| Category | Metric | Range | Description |
|----------|--------|-------|-------------|
| **Automated** | VisComp | 0–100 | Mean of normalized aesthetic and image-quality scores (`VisualQuality`) |
| | MotSmooth | 0–100 | Motion smoothness from RAFT forward-flow reconstruction |
| | ObjConsist | 0–100 | Object identity consistency (DINOv2) |
| | 3DConsist | 0–100 | Geometric 3D consistency (Depth Anything V2) |
| | CamCtrl | 0–100 | Rotational ATE normalized by net GT rotation with a 10° floor |
| | ImgReward | 0–100 | ImageReward on synthetic clips only |
| **Object Memory** | ORS | 0–100 | Object Reappearance Score (pooled mean × 100) |
| **Pixel Fidelity** | PSNR | dB | Peak signal-to-noise ratio |
| | SSIM | 0–1 | Structural similarity |
| | LPIPS ↓ | 0–1 | Perceptual distance (lower is better) |
| **VQA** | VQA-IF | 0–100 | Instruction following |
| | VQA-OB | 0–100 | Object & background consistency |
| | VQA-CM | 0–100 | Continuity of memory |
| | VQA-PA | 0–100 | Physics adherence |
| | VQA-All | 0–100 | Overall VQA score |

## Usage

### Build from evaluation outputs

Run the commands below from the `leaderboard/` directory. The script uses the most recently modified `eval_*.csv` in each model directory. To evaluate both splits, use [Step 1](../docs/step1-details.md#output) with `--mode both` and save one combined file for each model.

```bash
python leaderboard.py \
    --eval-dir path/to/outputs/ \
    --ors-dir  path/to/ors_results/ \
    --vqa-dir  path/to/vqa_results/ \
    --output   leaderboard.csv
```

### Aggregation

- `--subset all` (default) pools valid real and synthetic clips for each metric. ImageReward uses synthetic clips only. Use `--subset synthetic` or `--subset real` for a diagnostic view. Split filtering requires a `data_type` column in the per-clip CSVs. If a legacy file lacks this column, ensure its ImageReward scores cover synthetic clips only.
- [ORS](../docs/step2-details.md#frame-selection-and-scoring) gives every valid clip equal weight, using the final synthetic frame or the mapped real reappearance window. The local display multiplies the pooled mean by 100. A local score of 58.2 corresponds to 0.582 in Table 2 and on the public leaderboard.
- `--camctrl-scale percent` (default) reads CamCtrl on the current 0–100 scale. Use `--camctrl-scale fraction` only when all CamCtrl inputs use the older 0–1 scale. Convert mixed inputs to a single scale before aggregation.
- `--load` reads a previously aggregated table. To change the subset or CamCtrl scale, rebuild from per-clip files.

### Display formats

```bash
# Terminal (colored, default)
python leaderboard.py --load leaderboard.csv

# Sorted by a specific metric
python leaderboard.py --load leaderboard.csv --sort ORS

# GitHub Markdown table
python leaderboard.py --load leaderboard.csv --format markdown

# LaTeX table (for paper)
python leaderboard.py --load leaderboard.csv --format latex

# CSV
python leaderboard.py --load leaderboard.csv --format csv
```

### Directory structure

```
outputs/
├── lingbot-world/
│   └── eval_*.csv
├── wan2.2/
│   └── eval_*.csv
└── ...

ors_results/
├── LingBot-World/
│   └── ors_scores.csv
└── ...

vqa_results/
├── lingbot-world/
│   └── vqa_scores.csv
└── ...
```

## Adding a new model

1. Run `evaluation/run_eval.py` to produce the eval CSV
2. Run `evaluation/compute_ors.py` to produce ORS scores
3. Run the VQA pipeline to produce VQA scores
4. Re-run `leaderboard.py` — the new model is picked up automatically
