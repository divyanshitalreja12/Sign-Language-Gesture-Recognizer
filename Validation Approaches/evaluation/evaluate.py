import os
import sys
import json
import torch

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from evaluation.metrics import evaluate_with_confidence_rejection
from evaluation.latency import LatencyProfiler

def evaluate_model_pipeline(model, data_loader, model_type="lrcn", device="cpu", 
                            confidence_threshold=0.40, results_path=None):
    """
    Evaluates model performance on a dataset loader:
    - Calculates Top-1, Top-5 accuracy
    - Calculates confidence rejection metrics (tau=0.40)
    - Measures per-clip latency and latency breakdown
    - Saves JSON result if results_path is specified
    """
    model = model.to(device)
    model.eval()

    all_logits = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            all_logits.append(logits.cpu())
            all_targets.append(targets)

    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Evaluate metrics
    metrics = evaluate_with_confidence_rejection(all_logits, all_targets, threshold=confidence_threshold)

    # Measure latency on sample batch
    sample_inputs, _ = next(iter(data_loader))
    sample_clip = sample_inputs[:1]
    profiler = LatencyProfiler(model, model_type=model_type, device=device)
    latency_info = profiler.measure_clip_latency(sample_clip)

    metrics["latency_ms"] = latency_info["total_latency_ms"]
    metrics["latency_breakdown_ms"] = latency_info["breakdown_ms"]

    if results_path:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(metrics, f, indent=2)

    return metrics
