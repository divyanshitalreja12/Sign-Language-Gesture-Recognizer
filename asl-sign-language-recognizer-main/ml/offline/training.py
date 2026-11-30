"""Gated, resumable local experiments. Test data is never opened here."""

import gc
import hashlib
import random
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..cache import FeatureCache
from ..io import fingerprint, load_manifest, read_json, require_space, sha256, write_json
from ..metrics import classification_metrics, selection_key
from ..model import CNNLSTM, WEIGHTS, choose_device
from ..video import PREPROCESS, read_clip


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def rng_state():
    n = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
        "torch": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def atomic_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require_space(path.parent, 100 * 1024**2)
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    tmp.replace(path)


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ClipInputs:
    def __init__(self, model, manifest, frames, device, seed, cache_root=".cache/features"):
        self.model, self.manifest, self.frames, self.device, self.seed = (
            model,
            manifest,
            frames,
            device,
            seed,
        )
        self.cache = FeatureCache(cache_root)
        self.backbone = state_hash(model.cnn.state_dict())

    def one(self, row, view=None):
        aug_seed = (
            None if view is None else int(fingerprint([self.seed, row["video_id"], view])[:8], 16)
        )
        if self.model.fine_tune:
            return torch.from_numpy(read_clip(row["path"], self.frames, row, row["kind"], aug_seed))
        key = self.cache.key(
            self.backbone,
            self.manifest["fingerprint"],
            PREPROCESS,
            row["video_id"],
            self.frames,
            aug_seed,
        )
        features = self.cache.get(key)
        if features is None:
            clip = torch.from_numpy(read_clip(row["path"], self.frames, row, row["kind"], aug_seed))
            with torch.no_grad():
                features = self.model.encode(clip.unsqueeze(0).to(self.device))[0].cpu().numpy()
            self.cache.put(key, features)
        return torch.from_numpy(features)

    def batch(self, rows, view=None):
        return torch.stack([self.one(r, view) for r in rows]).to(self.device)

    def forward(self, batch):
        return self.model(batch) if self.model.fine_tune else self.model.classify(batch)


def usable_rows(manifest, split):
    return [
        r
        for r in manifest["samples"]
        if r["split"] == split
        and r["status"] == "usable"
        and (split != "train" or r.get("training_eligible", True))
    ]


def evaluate_rows(model, inputs, rows, batch_size=2):
    model.eval()
    values, targets = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            part = rows[i : i + batch_size]
            values.append(inputs.forward(inputs.batch(part)).cpu().numpy())
            targets.extend(r["label"] for r in part)
    if not values:
        raise ValueError("No usable evaluation samples")
    return np.concatenate(values), np.array(targets)


def prepare_rows(manifest, stage):
    train, val = usable_rows(manifest, "train"), usable_rows(manifest, "val")
    labels = manifest["labels"]
    if stage == "sanity":
        selected = [i for i in range(len(labels)) if sum(r["label"] == i for r in train) >= 2][:5]
        if len(selected) != 5:
            raise ValueError(
                "Sanity run requires at least two usable training clips in each of five classes"
            )
        rows = [
            dict(r, label=selected.index(i))
            for i in selected
            for r in [r for r in train if r["label"] == i][:2]
        ]
        return rows, rows, [labels[i] for i in selected]
    missing = sorted(set(range(len(labels))) - {r["label"] for r in train})
    if missing:
        raise ValueError(
            f"Full training blocked: missing training classes {[labels[i] for i in missing]}"
        )
    if not val:
        raise ValueError("Full training requires usable validation data")
    # Cross-split duplicate footage invalidates model selection. Keep the official
    # partitions intact and require an explicitly audited dataset correction.
    train_hash = {r["sha256"] for r in train}
    if any(r.get("sha256") in train_hash for r in manifest["samples"] if r["split"] != "train"):
        raise ValueError("Exact cross-split duplicates require dataset review before training")
    return train, val, labels


def validate_config(config):
    if config["stage"] not in {"sanity", "frozen", "finetune"} or config["frames"] not in {16, 32}:
        raise ValueError("Unsupported stage/frame count")
    for name in ("epochs", "patience", "batch_size", "effective_batch"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive")
    if config["effective_batch"] % config["batch_size"]:
        raise ValueError("Effective batch must be divisible by microbatch")


def train(
    manifest,
    config,
    output,
    sanity_report=None,
    initialize=None,
    resume=None,
    seed=None,
    frame_gate=None,
):
    manifest = load_manifest(manifest)
    config = read_json(config)
    if seed is not None:
        config["seed"] = seed
    validate_config(config)
    output = Path(output)
    if (output / "latest.pt").exists() and not resume:
        raise ValueError(
            "Run directory already has a checkpoint; use --resume or a new output directory"
        )
    if resume and initialize:
        raise ValueError("Use resume or initialize, not both")
    if config["stage"] != "sanity":
        if not sanity_report:
            raise ValueError("Full training requires --sanity-report from a passed five-class run")
        sanity = read_json(sanity_report)
        if (
            not sanity.get("sanity_passed")
            or sanity["dataset_fingerprint"] != manifest["fingerprint"]
            or sanity.get("preprocessing") != PREPROCESS
        ):
            raise ValueError("Sanity gate failed or belongs to a different dataset")
    if config["frames"] == 32:
        gate = read_json(frame_gate) if frame_gate else {}
        if (
            gate.get("config", {}).get("frames") != 16
            or gate.get("config", {}).get("stage") == "sanity"
            or gate.get("best_validation", {}).get("top1", 0) < 0.2
            or gate.get("dataset_fingerprint") != manifest["fingerprint"]
        ):
            raise ValueError(
                "32 frames require a 16-frame run with validation Top-1 >=20% on this dataset"
            )
        if gate["config"]["stage"] != config["stage"]:
            raise ValueError(
                "32-frame experiment must retain the qualifying 16-frame training recipe"
            )
    train_rows, val_rows, labels = prepare_rows(manifest, config["stage"])
    # Catch external modifications after auditing, before reusing features.
    for row in train_rows + val_rows:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"Video changed since audit: {row['video_id']}")
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    device, device_note = choose_device(config["device"])
    print(device_note, flush=True)
    fine_tune = config["stage"] == "finetune"
    if fine_tune and not (initialize or resume):
        raise ValueError("Fine-tuning requires --initialize from a frozen baseline")
    model = CNNLSTM(len(labels), pretrained=not (initialize or resume), fine_tune=fine_tune).to(
        device
    )
    if initialize:
        initial = torch.load(initialize, map_location="cpu", weights_only=True)
        if (
            initial["labels"] != labels
            or initial["dataset_fingerprint"] != manifest["fingerprint"]
            or initial.get("preprocessing") != PREPROCESS
        ):
            raise ValueError("Initialization labels/dataset do not match")
        if initial["config"]["stage"] != "frozen" or initial["config"]["seed"] != config["seed"]:
            raise ValueError("Fine-tuning requires a frozen baseline with the same seed")
        model.load_state_dict(initial["model"])
    groups = [
        {
            "params": list(model.lstm.parameters())
            + list(model.classifier.parameters())
            + (list(model.attention.parameters()) if hasattr(model, "attention") else []),
            "lr": config["learning_rate"],
        }
    ]
    if fine_tune:
        groups.append(
            {
                "params": [p for p in model.cnn.parameters() if p.requires_grad],
                "lr": config["cnn_learning_rate"],
            }
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    # Cosine annealing: smoothly decays LR over the full epoch budget.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config["learning_rate"] * 0.01
    )
    inputs = ClipInputs(model, manifest, config["frames"], device, config["seed"])
    start_epoch, stale, best, history = 0, 0, None, []
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if (
            saved["config"] != config
            or saved["dataset_fingerprint"] != manifest["fingerprint"]
            or saved.get("preprocessing") != PREPROCESS
        ):
            raise ValueError("Resume requires the identical configuration and dataset")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, stale, best, history = (
            saved["epoch"] + 1,
            saved["stale"],
            saved["best"],
            saved["history"],
        )
        restore_rng(saved["rng"])
        inputs.backbone = state_hash(model.cnn.state_dict())
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "samples.json",
        {
            "train": [r["video_id"] for r in train_rows],
            "validation": [r["video_id"] for r in val_rows],
            "evaluation_role": "training-only sanity"
            if config["stage"] == "sanity"
            else "validation",
        },
    )
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    interrupted = False
    try:
        for epoch in range(start_epoch, config["epochs"]):
            begin = time.monotonic()
            model.train()
            # Re-draw balanced order each epoch using a deterministic per-epoch seed.
            epoch_rng = np.random.default_rng([config["seed"], epoch])
            label_counts_ep = Counter(r["label"] for r in train_rows)
            ep_weights = np.array([1.0 / label_counts_ep[r["label"]] for r in train_rows])
            ep_weights /= ep_weights.sum()
            order = epoch_rng.choice(
                len(train_rows), size=len(train_rows), replace=True, p=ep_weights
            )
            loss_sum = 0.0
            for offset in range(0, len(order), config["effective_batch"]):
                group = order[offset : offset + config["effective_batch"]]
                optimizer.zero_grad(set_to_none=True)
                for j in range(0, len(group), config["batch_size"]):
                    rows = [train_rows[k] for k in group[j : j + config["batch_size"]]]
                    view = (
                        None
                        if not config["augmentation_views"]
                        else epoch % config["augmentation_views"]
                    )
                    batch = inputs.batch(rows, view)
                    targets = torch.tensor([r["label"] for r in rows], device=device)
                    loss = loss_fn(inputs.forward(batch), targets)
                    loss_sum += float(loss.detach().cpu())
                    (loss / len(group)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if offset % (config["effective_batch"] * 10) == 0 or offset + len(group) == len(
                    order
                ):
                    write_json(
                        output / "progress.json",
                        {
                            "phase": "training",
                            "epoch": epoch + 1,
                            "max_epochs": config["epochs"],
                            "samples_processed": offset + len(group),
                            "training_samples": len(order),
                            "epoch_elapsed_s": time.monotonic() - begin,
                            "stage": config["stage"],
                            "frames": config["frames"],
                            "seed": config["seed"],
                        },
                    )
            write_json(
                output / "progress.json",
                {
                    "phase": "sanity evaluation" if config["stage"] == "sanity" else "validation",
                    "epoch": epoch + 1,
                    "max_epochs": config["epochs"],
                    "stage": config["stage"],
                    "frames": config["frames"],
                    "seed": config["seed"],
                    "validation_samples": len(val_rows),
                },
            )
            logits, targets = evaluate_rows(model, inputs, val_rows, config["batch_size"])
            metrics = classification_metrics(logits, targets, labels)
            # Step cosine LR every epoch.
            scheduler.step()
            improved = best is None or selection_key(metrics) > selection_key(best)
            stale = 0 if improved else stale + 1
            if improved:
                best = metrics
            elapsed = time.monotonic() - begin
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": loss_sum / len(train_rows),
                    "validation_top1": metrics["top1"],
                    "validation_loss": metrics["loss"],
                    "elapsed_s": elapsed,
                    "peak_process_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "mps_allocated_bytes": torch.mps.current_allocated_memory()
                    if device.type == "mps"
                    else None,
                }
            )
            # The last microbatch, its gradients, and validation arrays are no
            # longer needed. Release them before serializing the checkpoint so
            # macOS does not grow swap and transiently cross the 4 GiB disk
            # reserve on memory-constrained Apple Silicon machines.
            optimizer.zero_grad(set_to_none=True)
            del batch, targets, logits
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            checkpoint = {
                "schema_version": 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "rng": rng_state(),
                "config": config,
                "labels": labels,
                "preprocessing": PREPROCESS,
                "weights_source": WEIGHTS,
                "dataset_fingerprint": manifest["fingerprint"],
                "best": best,
                "stale": stale,
                "history": history,
                "validation_metrics": metrics,
            }
            atomic_checkpoint(output / "latest.pt", checkpoint)
            if improved:
                atomic_checkpoint(output / "best.pt", checkpoint)
            report = {
                "config": config,
                "dataset_fingerprint": manifest["fingerprint"],
                "device": str(device),
                "preprocessing": PREPROCESS,
                "device_note": device_note,
                "best_validation": best,
                "history": history,
                "sanity_passed": config["stage"] == "sanity" and best["top1"] >= 0.95,
                "training_samples": len(train_rows),
                "validation_samples": len(val_rows),
                "evaluation_role": "training-only sanity"
                if config["stage"] == "sanity"
                else "validation",
                "status": "running",
            }
            write_json(output / "report.json", report)
            print(
                f"epoch {epoch + 1}: train loss {loss_sum / len(train_rows):.4f}, "
                f"{'sanity train' if config['stage'] == 'sanity' else 'validation'} Top-1 {metrics['top1']:.1%}, {elapsed:.1f}s",
                flush=True,
            )
            if config["stage"] == "sanity" and best["top1"] >= 0.95:
                break
            if stale >= config["patience"]:
                break
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted. Last completed epoch remains resumable.", flush=True)
    report_path = output / "report.json"
    if report_path.exists():
        report = read_json(report_path)
        report["status"] = "interrupted" if interrupted else "complete"
        write_json(report_path, report)
        write_json(
            output / "progress.json",
            {
                "phase": report["status"],
                "stage": config["stage"],
                "epochs_completed": len(report["history"]),
                "best_top1": report["best_validation"]["top1"],
            },
        )
        from ..reporting import training_plots

        training_plots(report, output)
        return {
            "output": str(output),
            "status": report["status"],
            "top1": report["best_validation"]["top1"],
            "sanity_passed": report["sanity_passed"],
        }
    raise ValueError("Training stopped before the first completed epoch")


def extract_features(manifest, frames=16, device="auto", seed=17, views=3):
    manifest = load_manifest(manifest)
    selected_device, note = choose_device(device)
    print(note, flush=True)
    seed_everything(seed)
    model = CNNLSTM(pretrained=True).to(selected_device).eval()
    inputs = ClipInputs(model, manifest, frames, selected_device, seed)
    counts = {}
    for split in ("train", "val"):
        rows = usable_rows(manifest, split)
        for idx, row in enumerate(rows):
            for view in [None] + list(range(views)) if split == "train" else [None]:
                inputs.one(row, view)
            if (idx + 1) % 50 == 0:
                print(f"{split}: {idx + 1}/{len(rows)}", flush=True)
        counts[split] = len(rows)
    return counts
