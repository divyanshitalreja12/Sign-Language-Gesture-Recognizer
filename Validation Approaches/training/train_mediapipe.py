import os
import sys
import yaml
import json
import torch
from torch.utils.data import DataLoader

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from utils.path_utils import resolve_path
from data.dataset import ASLDataset
from models.mediapipe_lstm import MediaPipe_LSTM
from training.common_trainer import Trainer
from evaluation.evaluate import evaluate_model_pipeline

def run_mediapipe_experiment(config_path="Validation Approaches/configs/mediapipe_lstm.yaml", 
                             is_smoke_test=False, results_name="mediapipe.json"):
    config_path = resolve_path(config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    num_classes = 5 if is_smoke_test else config.get("num_classes", 100)

    # Datasets with mode="mediapipe" (fixed 128D input representation)
    train_dataset = ASLDataset(mode="mediapipe", subset="train", num_classes=num_classes, is_smoke_test=is_smoke_test)
    val_dataset = ASLDataset(mode="mediapipe", subset="val", num_classes=num_classes, is_smoke_test=is_smoke_test)
    test_dataset = ASLDataset(mode="mediapipe", subset="test", num_classes=num_classes, is_smoke_test=is_smoke_test)

    train_loader = DataLoader(train_dataset, batch_size=config.get("batch_size", 16), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.get("batch_size", 16), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.get("batch_size", 16), shuffle=False)

    # Model
    model = MediaPipe_LSTM(
        feature_dim=config.get("feature_dim", 128),
        num_classes=num_classes,
        hidden_size=config.get("hidden_size", 256),
        num_layers=config.get("num_lstm_layers", 2),
        dropout=config.get("dropout", 0.3)
    )

    # Trainer
    max_epochs = 3 if is_smoke_test else config.get("max_epochs", 20)
    patience = config.get("early_stopping_patience", 5)
    trainer = Trainer(model, train_loader, val_loader, device=device, lr=config.get("learning_rate", 0.001),
                      max_epochs=max_epochs, patience=patience)

    model_name = "MediaPipe_LSTM_smoke" if is_smoke_test else "MediaPipe_LSTM"
    train_info = trainer.fit(model_name=model_name)

    # Evaluate on test set
    results_path = resolve_path(os.path.join("Validation Approaches/results/metrics", results_name))
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    eval_metrics = evaluate_model_pipeline(
        model, test_loader, model_type="mediapipe", device=device,
        confidence_threshold=config.get("confidence_threshold", 0.40),
        results_path=results_path
    )

    # Combine training and eval metrics
    eval_metrics.update(train_info)
    eval_metrics["model_name"] = "MediaPipe_LSTM"
    eval_metrics["representation"] = config.get("representation")
    eval_metrics["temporal_model"] = config.get("temporal_model")

    with open(results_path, 'w') as f:
        json.dump(eval_metrics, f, indent=2)

    print(f"[Model 3] Completed MediaPipe+LSTM. Results saved to {results_path}")
    return eval_metrics

if __name__ == "__main__":
    run_mediapipe_experiment(is_smoke_test=True)
