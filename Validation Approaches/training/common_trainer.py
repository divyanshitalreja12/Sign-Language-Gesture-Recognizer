import os
import time
import json
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
import sys
from torch.utils.data import DataLoader
from tqdm import tqdm       

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from utils.path_utils import resolve_path

def count_parameters(model):
    """
    Returns (total_params, trainable_params).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def get_model_size_mb(model):
    """
    Estimates model size in MB.
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_all_mb = (param_size + buffer_size) / (1024 ** 2)
    return round(size_all_mb, 3)

class Trainer:
    """
    Unified Training Pipeline for all 4 validation models.
    Supports early stopping (patience=5), equal epoch budget, timing, and checkpointing.
    """
    def __init__(self, model, train_loader, val_loader, device="cpu", 
                 lr=0.001, weight_decay=0.0001, max_epochs=20, patience=5, checkpoint_dir="Validation Approaches/results/checkpoints"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_epochs = max_epochs
        self.patience = patience
        self.checkpoint_dir = resolve_path(checkpoint_dir)

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=2)

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in self.train_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        epoch_loss = running_loss / max(total, 1)
        epoch_acc = correct / max(total, 1)
        return epoch_loss, epoch_acc

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                logits = self.model(inputs)
                loss = self.criterion(logits, targets)

                running_loss += loss.item() * inputs.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == targets).sum().item()
                total += targets.size(0)

        val_loss = running_loss / max(total, 1)
        val_acc = correct / max(total, 1)
        return val_loss, val_acc

    def fit(self, model_name="model"):
        start_time = time.time()
        best_val_loss = float('inf')
        best_val_acc = 0.0
        best_epoch = 0
        ckpt_path = os.path.join(self.checkpoint_dir, f"{model_name}_best.pt")
        if os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
            except Exception:
                pass

        print(f"\n--- Training {model_name} (Max Epochs: {self.max_epochs}, Early Stopping Patience: {self.patience}) ---")

        for epoch in range(1, self.max_epochs + 1):
            t_loss, t_acc = self.train_epoch()
            v_loss, v_acc = self.validate()
            self.scheduler.step(v_loss)

            print(f"Epoch {epoch:02d}/{self.max_epochs:02d} | Train Loss: {t_loss:.4f}, Train Acc: {t_acc*100:.2f}% | Val Loss: {v_loss:.4f}, Val Acc: {v_acc*100:.2f}%", flush=True)

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_val_acc = v_acc
                best_epoch = epoch
                patience_counter = 0
                # Save best model checkpoint
                ckpt_path = os.path.join(self.checkpoint_dir, f"{model_name}_best.pt")
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch} (Best epoch: {best_epoch}).")
                    break

        total_time_min = round((time.time() - start_time) / 60.0, 2)
        total_params, trainable_params = count_parameters(self.model)
        model_size_mb = get_model_size_mb(self.model)

        # Load best checkpoint
        best_ckpt_path = os.path.join(self.checkpoint_dir, f"{model_name}_best.pt")
        if os.path.exists(best_ckpt_path):
            self.model.load_state_dict(torch.load(best_ckpt_path, map_location=self.device))

        return {
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc * 100, 2),
            "training_time_minutes": total_time_min,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "model_size_mb": model_size_mb
        }
