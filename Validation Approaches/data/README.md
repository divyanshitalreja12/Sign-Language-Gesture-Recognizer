# Dataset & Splits Configuration

This folder handles the acquisition, loading, and preprocessing of WLASL (Word-Level American Sign Language) video dataset clips.

## WLASL-100 & Split Files
- Primary dataset split file: `nslt_100.json` (Signer-independent split: Train, Validation, Test).
- Standard frame count: 16 frames per video clip.
- Standard spatial resolution: 224x224.

## Data Guidelines & Policies
1. **Synthetic Data**: Used **strictly** for unit testing and Stage 1 smoke testing.
2. **Benchmark Evidence**: Stage 2 benchmark evaluation uses real WLASL-100 videos with official `nslt_100.json` split declarations.
