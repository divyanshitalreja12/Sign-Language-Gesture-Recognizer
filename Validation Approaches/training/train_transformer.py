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
from models.cnn_transformer import MobileNetV2_Transformer
from training.common_trainer import Trainer
from evaluation.evaluate import evaluate_model_pipeline

def run_transformer_experiment(config_path="Validation Approaches/configs/transformer.yaml", 
                                is_smoke_test=False, results_name="transformer.json"):
    config_path = resolve_path(config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    num_classes = 5 if is_smoke_test else config.get("num_classes", 100)

    # Datasets
    train_dataset = ASLDataset(mode="rgb", subset="train", num_classes=num_classes, is_smoke_test=is_smoke_test)
    val_dataset = ASLDataset(mode="rgb", subset="val", num_classes=num_classes, is_smoke_test=is_smoke_test)
    test_dataset = ASLDataset(mode="rgb", subset="test", num_classes=num_classes, is_smoke_test=is_smoke_test)

    train_loader = DataLoader(train_dataset, batch_size=config.get("batch_size", 8), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.get("batch_size", 8), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.get("batch_size", 8), shuffle=False)

    # Model
    model = MobileNetV2_Transformer(
        num_classes=num_classes,
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 4),
        num_layers=config.get("num_encoder_layers", 2),
        dim_feedforward=config.get("dim_feedforward", 512),
        dropout=config.get("dropout", 0.1)
    )

    # Trainer
    max_epochs = 3 if is_smoke_test else config.get("max_epochs", 20)
    patience = config.get("early_stopping_patience", 5)
    trainer = Trainer(model, train_loader, val_loader, device=device, lr=config.get("learning_rate", 0.0005),
                      max_epochs=max_epochs, patience=patience)

    model_name = "MobileNetV2_Transformer_smoke" if is_smoke_test else "MobileNetV2_Transformer"
    train_info = trainer.fit(model_name=model_name)

    # Evaluate on test set
    results_path = resolve_path(os.path.join("Validation Approaches/results/metrics", results_name))
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    eval_metrics = evaluate_model_pipeline(
        model, test_loader, model_type="transformer", device=device,
        confidence_threshold=config.get("confidence_threshold", 0.40),
        results_path=results_path
    )

    # Combine training and eval metrics
    eval_metrics.update(train_info)
    eval_metrics["model_name"] = "MobileNetV2_Transformer"
    eval_metrics["representation"] = config.get("representation")
    eval_metrics["temporal_model"] = config.get("temporal_model")

    with open(results_path, 'w') as f:
        json.dump(eval_metrics, f, indent=2)

    print(f"[Model 2] Completed MobileNetV2+Transformer. Results saved to {results_path}")
    return eval_metrics

if __name__ == "__main__":
    run_transformer_experiment(is_smoke_test=True)
