"""Training pipeline for LandmarkClassifier on MediaPipe spatial-temporal sequences."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import ENHANCED_FEATURE_DIM, FEATURE_DIM, compute_enhanced_features


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Focal Loss with label smoothing to penalize hard signs and avoid overconfidence."""

    def __init__(self, gamma=2.2, label_smoothing=0.08):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = torch.nn.functional.cross_entropy(
            inputs, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class LandmarkDataset(Dataset):
    def __init__(self, samples, landmark_dir="data/landmarks", augment=False):
        self.samples = samples
        self.landmark_dir = Path(landmark_dir)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _augment(self, coords):
        T = coords.shape[0]
        pts = coords.reshape(T, -1, 3).copy()
        mask = np.any(pts != 0, axis=-1, keepdims=True)

        # 1. Scale jitter: ±8%
        scale = np.random.uniform(0.92, 1.08)
        pts = np.where(mask, pts * scale, 0.0)

        # 2. Planar rotation: ±8 degrees in (x, y)
        theta = np.radians(np.random.uniform(-8.0, 8.0))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

        for t in range(T):
            xy = pts[t, :, :2]
            valid = np.any(xy != 0, axis=-1)
            pts[t, valid, :2] = np.dot(xy[valid], rot_mat)

        # 3. Spatial translation jitter (±0.02 in x, y)
        shift_xy = np.random.uniform(-0.02, 0.02, size=(1, 1, 2)).astype(np.float32)
        pts[:, :, :2] = np.where(mask[:, :, :2], pts[:, :, :2] + shift_xy, 0.0)

        # 4. Subtle coordinate Gaussian noise on active points
        noise = np.random.normal(0, 0.005, pts.shape).astype(np.float32)
        pts = np.where(mask, pts + noise, 0.0)

        # 5. Temporal Frame Cutout (dropout 1-3 consecutive frames with 50% prob)
        if np.random.random() < 0.5:
            drop_len = np.random.randint(1, 4)
            start_t = np.random.randint(0, max(1, T - drop_len))
            pts[start_t : start_t + drop_len] = 0.0

        # 6. Hand Occlusion / tracking dropout (with 25% prob, briefly zero out one hand)
        if np.random.random() < 0.25:
            hand_idx = 0 if np.random.random() < 0.5 else 21  # Left hand: 0-21, Right hand: 21-42
            occ_len = np.random.randint(2, 6)
            start_occ = np.random.randint(0, max(1, T - occ_len))
            pts[start_occ : start_occ + occ_len, hand_idx : hand_idx + 21, :] = 0.0

        # 7. Mirror (Horizontal Flip & Hand Swap) with 50% prob for handedness invariance
        if np.random.random() < 0.5:
            pts[:, :, 0] = -pts[:, :, 0]
            # Swap left hand (0:21) and right hand (21:42)
            left_hand = pts[:, 0:21, :].copy()
            right_hand = pts[:, 21:42, :].copy()
            pts[:, 0:21, :] = right_hand
            pts[:, 21:42, :] = left_hand

        # 8. Depth (Z-axis) perturbation ±15% (camera distance / pitch variation)
        z_scale = np.random.uniform(0.85, 1.15)
        pts[:, :, 2] = np.where(pts[:, :, 2] != 0, pts[:, :, 2] * z_scale, 0.0)

        return pts.reshape(T, -1).astype(np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        npy_path = self.landmark_dir / f"{sample['video_id']}.npy"

        if npy_path.exists():
            coords = np.load(npy_path, allow_pickle=False)
        else:
            coords = np.zeros((30, FEATURE_DIM), dtype=np.float32)

        if self.augment:
            coords = self._augment(coords)

        features = compute_enhanced_features(coords)
        return torch.from_numpy(features), sample["label"]


def train_epoch(model, loader, criterion, optimizer, scheduler, device, mixup_prob=0.3):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        # Mixup regularization
        if mixup_prob > 0 and np.random.random() < mixup_prob and len(y) > 1:
            lam = float(np.random.beta(0.3, 0.3))
            perm = torch.randperm(len(y), device=device)
            mixed_x = lam * x + (1.0 - lam) * x[perm]
            logits = model(mixed_x)
            loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
        else:
            logits = model(x)
            loss = criterion(logits, y)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += len(y)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, top5_correct, total = 0.0, 0, 0, 0
    all_logits, all_targets = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()

        # Top-5
        top5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
        top5_correct += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()

        total += len(y)
        all_logits.append(logits.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / max(total, 1)
    top1 = correct / max(total, 1)
    top5 = top5_correct / max(total, 1)
    return avg_loss, top1, top5, np.concatenate(all_logits), np.concatenate(all_targets)


def train_landmark_model(
    manifest_path="reports/dataset/manifest.json",
    landmark_dir="data/landmarks",
    output_dir="artifacts/landmarks",
    epochs=75,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-3,
    hidden_dim=512,
    lstm_layers=3,
    seed=42,
    device="auto",
):
    seed_everything(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path) as f:
        manifest = json.load(f)

    samples = manifest["samples"]
    labels = manifest["labels"]
    num_classes = len(labels)

    # Check available landmarks
    cached_ids = {p.stem for p in Path(landmark_dir).glob("*.npy")}
    train_samples = [s for s in samples if s["split"] == "train" and s["video_id"] in cached_ids]
    val_samples = [s for s in samples if s["split"] == "val" and s["video_id"] in cached_ids]
    test_samples = [s for s in samples if s["split"] == "test" and s["video_id"] in cached_ids]

    print("Loaded samples with cached landmarks:")
    print(f"  Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    if not train_samples:
        raise ValueError("No training samples found in landmark cache. Run extraction first.")

    train_ds = LandmarkDataset(train_samples, landmark_dir=landmark_dir, augment=True)
    val_ds = LandmarkDataset(val_samples, landmark_dir=landmark_dir, augment=False)
    test_ds = LandmarkDataset(test_samples, landmark_dir=landmark_dir, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Choose device
    if device == "auto":
        dev = torch.device(
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)
    print(f"Using device: {dev}")

    model = LandmarkClassifier(
        in_features=ENHANCED_FEATURE_DIM,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
    ).to(dev)
    criterion = FocalLoss(gamma=2.2, label_smoothing=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=100.0,
    )

    best_val_top1 = 0.0
    best_checkpoint = out_dir / "best_landmark_model.pt"
    history = []

    print(
        f"\nBeginning Landmark Training for {epochs} epochs (Enhanced 705-dim + FocalLoss + OneCycleLR)..."
    )
    start_time = time.monotonic()

    for epoch in range(1, epochs + 1):
        ep_start = time.monotonic()
        train_loss, train_top1 = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, dev
        )
        val_loss, val_top1, val_top5, _, _ = evaluate(model, val_loader, criterion, dev)

        ep_time = time.monotonic() - ep_start
        is_best = val_top1 > best_val_top1
        if is_best:
            best_val_top1 = val_top1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "in_features": ENHANCED_FEATURE_DIM,
                    "hidden_dim": hidden_dim,
                    "lstm_layers": lstm_layers,
                    "num_classes": num_classes,
                    "labels": labels,
                    "best_val_top1": best_val_top1,
                    "val_top5": val_top5,
                },
                best_checkpoint,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_top1": train_top1,
                "val_loss": val_loss,
                "val_top1": val_top1,
                "val_top5": val_top5,
            }
        )

        star = " ★" if is_best else ""
        print(
            f"Epoch {epoch:2d}/{epochs:2d} ({ep_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_top1 * 100:5.1f}% | "
            f"Val Loss: {val_loss:.4f} Top-1: {val_top1 * 100:5.1f}% Top-5: {val_top5 * 100:5.1f}%{star}"
        )

    total_time = time.monotonic() - start_time
    print(
        f"\nTraining completed in {total_time / 60:.2f} min! Best Val Top-1: {best_val_top1 * 100:.1f}%"
    )

    # Evaluate best checkpoint on official Test split
    if best_checkpoint.exists() and len(test_samples) > 0:
        checkpoint = torch.load(best_checkpoint, map_location=dev)
        model.load_state_dict(checkpoint["model_state"])
        test_loss, test_top1, test_top5, all_logits, all_targets = evaluate(
            model, test_loader, criterion, dev
        )
        print("\n==========================================")
        print("🏆 OFFICIAL TEST SPLIT RESULTS:")
        print(f"   Top-1 Accuracy: {test_top1 * 100:.1f}%")
        print(f"   Top-5 Accuracy: {test_top5 * 100:.1f}%")
        print("==========================================")

        # Compute per-class accuracy
        all_preds = np.argmax(all_logits, axis=1)
        matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        for t, p in zip(all_targets, all_preds):
            matrix[t, p] += 1
        support = matrix.sum(axis=1)
        tp = matrix.diagonal()
        recall = np.where(support > 0, tp / support, 0.0)

        per_class_summary = []
        for i in range(num_classes):
            if support[i] > 0:
                per_class_summary.append(
                    {
                        "gloss": labels[i],
                        "support": int(support[i]),
                        "correct": int(tp[i]),
                        "recall": float(recall[i]),
                    }
                )

        # Sort by recall
        per_class_summary.sort(key=lambda x: x["recall"])
        worst_10 = per_class_summary[:10]
        best_10 = per_class_summary[-10:]

        print("\n── 10 Hardest Classes on Test Split ──")
        for item in worst_10:
            print(
                f"  {item['gloss']:<15} {item['correct']}/{item['support']} ({item['recall'] * 100:.0f}%)"
            )

        print("\n── 10 Best Classes on Test Split ──")
        for item in best_10:
            print(
                f"  {item['gloss']:<15} {item['correct']}/{item['support']} ({item['recall'] * 100:.0f}%)"
            )

        report = {
            "best_epoch": checkpoint["epoch"],
            "best_val_top1": best_val_top1,
            "test_top1": test_top1,
            "test_top5": test_top5,
            "training_time_s": total_time,
            "worst_classes": worst_10,
            "best_classes": best_10,
            "history": history,
        }
        with open(out_dir / "report.json", "w") as f:
            json.dump(report, f, indent=2)

    return best_checkpoint
