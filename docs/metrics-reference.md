# Metrics Reference

## Automated Metrics (0–100 scale)

| Metric | Short | Description | Backbone | Phases |
|--------|-------|-------------|----------|--------|
| Visual composite | VisComp | Mean of normalized aesthetic and image-quality scores | LAION aesthetic (CLIP ViT-L/14) and selected image-quality backend | Full video |
| Motion Smoothness | MotSmooth | Forward-flow reconstruction error measured on RGB in [0, 1] | RAFT-Large | V + R |
| Object Identity Consistency | ObjConsist | Whether the object looks the same after reappearing | DINOv2 ViT-B/14 | R vs frame 0 |
| Geo3D Consistency | 3DConsist | Geometric depth map consistency | Depth Anything V2 | V + R |
| Camera Controllability | CamCtrl | Rotational RMSE relative to net GT rotation with a 10° floor | MapAnything | Full video |
| ImageReward | ImgReward | Mean sigmoid score for the text prompt | ImageReward | Five frames per synthetic clip |

The local leaderboard labels the `VisualQuality` CSV column **VisComp**. Check `ImageQualityBackend` for the selected image-quality measure. See [Step 1](step1-details.md#scoring-details) for backend selection, flow normalization and the CamCtrl formula.

## Object Reappearance Score (ORS)

[Step 2](step2-details.md#frame-selection-and-scoring) scores SAM-3 detections on the final synthetic frame or the full mapped real reappearance window. It averages frame scores within each clip and gives each valid clip equal weight in one pooled mean. The CSV, paper and public leaderboard use 0–1. The local leaderboard displays ORS × 100.

## Pixel Fidelity (native units)

| Metric | Description | Range | Phases |
|--------|-------------|-------|--------|
| PSNR | Peak signal-to-noise ratio vs GT | dB (higher = better) | Per phase (V/D/R) and whole video |
| SSIM | Structural similarity vs GT | 0–1 (higher = better) | Per phase (V/D/R) and whole video |
| LPIPS | Perceptual distance vs GT | 0–1 (lower = better) | Per phase (V/D/R) and whole video |

## VQA Metrics (0–100 scale)

| Metric | Short | Description |
|--------|-------|-------------|
| Instruction Following | VQA-IF | Did the video follow the requested camera movements and events? |
| Object & Background | VQA-OB | Are object identity and background details consistent? |
| Continuity of Memory | VQA-CM | Does the model preserve object state while out of frame? |
| Physics Adherence | VQA-PA | Are lighting, shadows, and motion physically plausible? |
