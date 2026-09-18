import os
import sys
import time
import json
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from training.train_baseline import run_baseline_experiment
from training.train_transformer import run_transformer_experiment
from training.train_mediapipe import run_mediapipe_experiment
from training.train_yolo import run_yolo_experiment
from webcam_probe.evaluate_webcam import WebcamProbeDataset
from evaluation.metrics import calculate_topk_accuracy
from evaluation.compare_models import generate_comparison_table, generate_plots, generate_final_report

def evaluate_webcam_probe_for_model(model_obj, mode="rgb", num_classes=100, device="cpu"):
    dataset = WebcamProbeDataset(mode=mode, num_classes=num_classes)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model_obj = model_obj.to(device)
    model_obj.eval()

    all_logits, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model_obj(inputs)
            all_logits.append(logits.cpu())
            all_targets.append(targets)

    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    topk = calculate_topk_accuracy(all_logits, all_targets, k=(1, 5))
    return topk["top1"], topk["top5"]

def main():
    print("==================================================")
    print("     STAGE 2 — WLASL-100 BENCHMARK EXPERIMENTS   ")
    print("==================================================")
    print("Running 4 candidate architectures under identical experimental conditions...\n")

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Model 1 Baseline
    print("\n>>> [1/4] Training Model 1: MobileNetV2 + 2-layer LSTM (PRD Model)...")
    res1 = run_baseline_experiment(is_smoke_test=False, results_name="baseline.json")

    # 2. Model 2 Transformer
    print("\n>>> [2/4] Training Model 2: MobileNetV2 + Transformer Encoder...")
    res2 = run_transformer_experiment(is_smoke_test=False, results_name="transformer.json")

    # 3. Model 3 MediaPipe
    print("\n>>> [3/4] Training Model 3: MediaPipe 128D + 2-layer LSTM...")
    res3 = run_mediapipe_experiment(is_smoke_test=False, results_name="mediapipe.json")

    # 4. Model 4 YOLO
    print("\n>>> [4/4] Training Model 4: YOLO Cropper + MobileNetV2 + 2-layer LSTM...")
    res4 = run_yolo_experiment(is_smoke_test=False, results_name="yolo_lstm.json")

    # STAGE 3 WEBCAM PROBE EVALUATION
    print("\n==================================================")
    print("      STAGE 3 — WEBCAM DOMAIN SHIFT PROBE        ")
    print("==================================================")

    model_configs = [
        ("baseline.json", "rgb"),
        ("transformer.json", "rgb"),
        ("mediapipe.json", "mediapipe"),
        ("yolo_lstm.json", "yolo")
    ]

    for json_name, mode in model_configs:
        json_path = os.path.join("Validation Approaches/results/metrics", json_name)
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)

            # Load model state from checkpoint
            from models.baseline_lrcn import MobileNetV2_LSTM
            from models.cnn_transformer import MobileNetV2_Transformer
            from models.mediapipe_lstm import MediaPipe_LSTM
            from models.yolo_cnn_lstm import YOLO_CNN_LSTM

            if "baseline" in json_name:
                m = MobileNetV2_LSTM(num_classes=100)
                ckpt = "Validation Approaches/results/checkpoints/MobileNetV2_LSTM_best.pt"
            elif "transformer" in json_name:
                m = MobileNetV2_Transformer(num_classes=100)
                ckpt = "Validation Approaches/results/checkpoints/MobileNetV2_Transformer_best.pt"
            elif "mediapipe" in json_name:
                m = MediaPipe_LSTM(num_classes=100)
                ckpt = "Validation Approaches/results/checkpoints/MediaPipe_LSTM_best.pt"
            else:
                m = YOLO_CNN_LSTM(num_classes=100)
                ckpt = "Validation Approaches/results/checkpoints/YOLO_CNN_LSTM_best.pt"

            if os.path.exists(ckpt):
                m.load_state_dict(torch.load(ckpt, map_location=device))

            webcam_top1, webcam_top5 = evaluate_webcam_probe_for_model(m, mode=mode, num_classes=100, device=device)
            wlasl_top1 = data.get("raw_top1", 0.0)
            domain_gap = round(max(0.0, wlasl_top1 - webcam_top1), 2)

            data["webcam_top1"] = webcam_top1
            data["webcam_top5"] = webcam_top5
            data["domain_gap_pct"] = domain_gap

            with open(json_path, 'w') as f:
                json.dump(data, f, indent=2)

            print(f"[Webcam Probe] {json_name}: WLASL Top1={wlasl_top1}%, Webcam Top1={webcam_top1}%, Gap={domain_gap}%")

    # Generate master comparison table, plots, and final report
    print("\n>>> Generating Master Comparison Table, Visualizations, and FINAL_REPORT.md...")
    df, metrics_data = generate_comparison_table()
    generate_plots(df)
    generate_final_report(df, metrics_data)

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    print("\n==================================================")
    print(f"  ALL EXPERIMENTS & VALIDATION COMPLETED IN {elapsed_min} MIN")
    print("  Artifacts saved under Validation Approaches/results/")
    print("==================================================")

if __name__ == "__main__":
    main()
