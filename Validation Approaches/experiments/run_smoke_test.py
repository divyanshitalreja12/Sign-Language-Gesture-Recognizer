import os
import sys
import time

# Ensure project root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from training.train_baseline import run_baseline_experiment
from training.train_transformer import run_transformer_experiment
from training.train_mediapipe import run_mediapipe_experiment
from training.train_yolo import run_yolo_experiment
from evaluation.compare_models import generate_comparison_table, generate_plots

def main():
    print("==================================================")
    print("      STAGE 1 — 5-CLASS SMOKE TEST EXECUTION     ")
    print("==================================================")
    print("Verifying end-to-end functionality for all 4 pipelines...\n")

    t0 = time.time()

    # 1. Model 1 Baseline
    print("\n>>> Running Model 1: MobileNetV2 + 2-layer LSTM...")
    res1 = run_baseline_experiment(is_smoke_test=True, results_name="baseline_smoke.json")

    # 2. Model 2 Transformer
    print("\n>>> Running Model 2: MobileNetV2 + Transformer Encoder...")
    res2 = run_transformer_experiment(is_smoke_test=True, results_name="transformer_smoke.json")

    # 3. Model 3 MediaPipe
    print("\n>>> Running Model 3: MediaPipe 128D + 2-layer LSTM...")
    res3 = run_mediapipe_experiment(is_smoke_test=True, results_name="mediapipe_smoke.json")

    # 4. Model 4 YOLO + CNN + LSTM
    print("\n>>> Running Model 4: YOLO Cropper + MobileNetV2 + 2-layer LSTM...")
    res4 = run_yolo_experiment(is_smoke_test=True, results_name="yolo_smoke.json")

    elapsed = round(time.time() - t0, 2)
    print("\n==================================================")
    print(f"   STAGE 1 SMOKE TEST COMPLETED IN {elapsed} SECONDS")
    print("   ALL 4 MODEL PIPELINES VERIFIED END-TO-END!     ")
    print("==================================================")

if __name__ == "__main__":
    main()
