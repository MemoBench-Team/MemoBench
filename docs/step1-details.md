# Step 1: Automated Metrics — Supplementary Details

## Additional Usage Examples

**Run on a specific GPU**

```bash
python evaluation/run_eval.py \
    --mode synthetic \
    --gen_root output/my-model/Synthetic \
    --device cuda:1
```

**Override synthetic prompts and select Laplacian sharpness**

```bash
python evaluation/run_eval.py \
    --mode synthetic \
    --gen_root output/my-model/Synthetic \
    --prompt_src_syn data/Synthetic_processed/metadata.csv \
    --iqa-backend laplacian
```

## All Options

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `synthetic` | Choose `synthetic`, `real`, or `both` |
| `--gen_root` | `output/Synthetic` or `output/Real` | Generated frames or videos for one split |
| `--gen_root_syn` | `output/Synthetic` | Synthetic input directory (for `--mode both`) |
| `--gen_root_real` | `output/Real` | Real input directory (for `--mode both`) |
| `--prompt_src_syn` | — | Override synthetic prompts with a CSV containing `video_folder` and `prompt` |
| `--prompt_src_real` | — | Optional real-clip diagnostics only. Supply `id` or `video_folder` and `prompt` |
| `--clip` | — | Evaluate only this clip ID (e.g., `Barnyard_001`) |
| `--scene` | — | Evaluate only this scene (e.g., `Barnyard`) |
| `--max_side` | `640` | Resize frames so the long side is at most this |
| `--sample_step` | `4` | Frame stride for temporal and quality metrics |
| `--iqa-backend` | `auto` | Automatically select the image-quality measure or use `laplacian` for sharpness |
| `--device` | auto | Device (`cuda`, `cuda:0`, `cuda:1`, `cpu`) |
| `--out_csv` | auto | CSV path for per-clip results |
| `--camera_ctrl` | `True` | Compute CameraControllability metric |

## Output

The default CSV is `outputs/eval_{mode}_{timestamp}.csv`. Each row identifies the clip, split and protocol (`v7`). Successful rows include scores, diagnostic values and phase boundaries. Failed rows include an `error` message. For the [local leaderboard](../leaderboard/README.md), use `--mode both` and write one combined file per model, such as `--out_csv outputs/MyModel/eval_both.csv`.

## Phase boundaries

The evaluator reads exit and return annotations from `data/Synthetic_processed/Synthetic_ExitReenter.xlsx` and `data/Real_Raw/Real_ExitReenter.xlsx`. The shared [reference counts](../evaluation/phase_reference_counts.csv) give the original MP4 length for each of 196 synthetic clips and the timestamp count for each of 164 real clips.

For `N` generated frames, [phases.py](../evaluation/phases.py) maps each zero-based index `t` with Python's `round(t / reference_frames * N)`. It clamps exit `h_start` to `[2, N-4]` and return `r_start` to `[h_start+2, N-1]`. This mapping requires at least six generated frames. The CSV records this reference count as `phase_reference_frames`. Pixel fidelity uses the actual GT media length (`gt_frames`), which can differ.

## Scoring details

- **VisComp** averages the normalized LAION aesthetic and image-quality scores. The default `--iqa-backend auto` tries CLIP-IQA+, then MUSIQ, then Laplacian sharpness. Use `--iqa-backend laplacian` to select the sharpness measure described in the supplement. Check `ImageQualityBackend` before comparing runs. The composite column remains `VisualQuality`.
- **MotSmooth** samples every fourth frame by default, starting separately at frame 0 and at `r_start`. It scores the inclusive intervals `[0, h_start]` and `[r_start, N-1]`. RAFT-Large receives RGB in `[-1, 1]`. The evaluator samples the second frame at `x + F12(x)` using forward flow and bilinear interpolation with border replication, then compares it with the first frame at `x` in RGB `[0, 1]`. Each phase scores `exp(-mean absolute error / 0.15)`. Phases shorter than three frames are skipped. A retained phase with fewer than three sampled frames scores zero. The clip score averages the retained phase scores and scales the result to 0–100.
- **CamCtrl** uses MapAnything to estimate generated poses. After first-frame alignment, the evaluator computes rotational RMSE and the net GT rotation from first to last frame. Equation (7) gives `100 × max(0, 1 − RMSE / max(net rotation, 10°))`. Both angles are rounded to three decimal places in degrees before scoring. The score retains full precision for aggregation. The released real-video reference poses use MapAnything. The historical HunyuanWorldPlay and HunyuanGameCraft runs used MegaSaM for real clips.
- **ImageReward** applies a sigmoid to each of five evenly spaced frame scores and averages them. Synthetic prompts come from the annotations unless overridden. The leaderboard uses only synthetic clips with valid scores.
- See the [metrics reference](metrics-reference.md) for object consistency, 3D consistency and pixel fidelity.
