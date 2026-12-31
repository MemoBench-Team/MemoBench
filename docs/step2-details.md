# Step 2: Object Reappearance Score (ORS) — Supplementary Details

## All Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model-name` | required | Model name (must match `MODEL_CONFIGS` key), or `all` |
| `--output-dir` | `ors_results` | Output directory |
| `--skip-existing` | off | Resume a compatible v7 run and include prior scores in the mean |

Use a fresh `--output-dir` when switching protocols or changing generated videos. With `--skip-existing`, the evaluator rejects unversioned files, other protocols, duplicate clips and invalid scores.

## Output

Each model gets one `ors_results/{ModelName}/ors_scores.csv` by default.

| Column | Description |
|--------|-------------|
| `clip_id` | Clip identifier (e.g., `Barnyard_001` or `009`) |
| `data_type` | `synthetic` or `real` |
| `scene` | Scene name |
| `n_gen` | Number of generated frames |
| `r_start` | Zero-based index of the first frame scored for ORS |
| `ors` | Object Reappearance Score (0–1) |
| `detection_rate` | Fraction of evaluated frames with a valid detection |
| `mean_confidence` | Mean SAM-3 confidence over detections, or zero if none |
| `n_r_frames` | Number of evaluated frames (one for synthetic clips) |
| `n_detected` | Number of frames with a valid detection |
| `protocol` | Scoring protocol, currently `v7` |

## Frame selection and scoring

The evaluator reads object descriptions from `data/sam3_metadata/synthetic_metadata.csv` and `real_metadata.csv`. For synthetic clips it extracts the subject phrase from the prompt when possible and falls back to `subject`. For real clips it uses `subject` directly.

| Split | Frames evaluated |
|-------|------------------|
| Synthetic | Only the last generated frame, `n_gen - 1`, even if reappearance begins earlier |
| Real | Every frame from the [mapped return index](step1-details.md#phase-boundaries) through the final frame, inclusive |

SAM-3 uses a confidence threshold of 0.0. The evaluator keeps masks covering 0.05%–50% of the image, widening the range to 0.05%–70% if necessary. The frame score is the highest confidence among qualifying masks, or zero if none qualify. No GT mask or IoU comparison is required.

A clip's ORS is its mean frame score, equivalent to `detection_rate × mean_confidence`. The model's ORS is **one mean across all valid synthetic and real clips**, with every clip weighted equally regardless of its frame count. The per-clip CSV, Table 2 and public leaderboard use 0–1. The local leaderboard multiplies this mean by 100.
