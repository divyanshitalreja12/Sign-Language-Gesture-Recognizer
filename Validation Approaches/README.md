# ASL Gesture Recognizer - Model Architecture Validation

This repository contains the experimental model validation framework for the **Sign Language Gesture Recognizer** OJT project.

## Objective
Validate the suitability of the proposed PRD model architecture (**MobileNetV2 + 2-layer LSTM**) by implementing and experimentally comparing **FOUR** distinct approaches for isolated American Sign Language (ASL) word recognition under strict, identical experimental conditions:

1. **Model 1 (PRD Baseline)**: MobileNetV2 + 2-layer LSTM (LRCN)
2. **Model 2 (CNN + Transformer)**: MobileNetV2 + Transformer Encoder
3. **Model 3 (MediaPipe + LSTM)**: Fixed 128D MediaPipe Hand Landmarks + 2-layer LSTM
4. **Model 4 (YOLO + CNN + LSTM)**: Pretrained YOLO Spatial Detector/Cropper + MobileNetV2 + 2-layer LSTM

> **Note**: Synthetic data is used strictly for pipeline/smoke testing (Stage 1). Real WLASL-100 videos with official `nslt_100.json` splits are used for Stage 2 benchmark evaluation.

## Directory Structure
- `configs/`: YAML configuration files for all 4 models.
- `data/`: Dataset download scripts, `nslt_100.json` parser, and unified DataLoader.
- `preprocessing/`: Frame samplers (16 frames @ 224x224), ImageNet normalization, MediaPipe 128D landmark extractor, YOLO hand/person cropper.
- `models/`: PyTorch implementations of Models 1–4.
- `training/`: Unified training loop with max 20 epochs, early stopping (patience=5), learning rate scheduling, and checkpointing.
- `evaluation/`: Metrics calculator (raw Top-1/Top-5, confidence rejection $\tau=0.40$, acceptance/rejection rates), latency breakdown analyzer, master model comparator.
- `experiments/`: Run scripts for Stage 1 (5-class smoke test) and Stage 2 (WLASL-100 benchmark).
- `webcam_probe/`: Domain-shift evaluation module for webcam video clips.
- `results/`: Output metrics (JSON format), comparison CSV, plots (`results/plots/`), and `FINAL_REPORT.md`.

## Execution Instructions

```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Run Stage 1 Smoke Test (Verifies all 4 pipelines end-to-end)
python experiments/run_smoke_test.py

# 3. Run Stage 2 WLASL-100 Benchmark
python experiments/run_wlasl100_experiments.py

# 4. Generate Master Comparison & Visualizations
python evaluation/compare_models.py
```
