import numpy as np
import torch

def calculate_topk_accuracy(logits, targets, k=(1, 5)):
    """
    Computes Top-k accuracy for specified k values.
    """
    maxk = max(k)
    batch_size = targets.size(0)

    _, pred = logits.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    res = {}
    for elem_k in k:
        correct_k = correct[:elem_k].reshape(-1).float().sum(0, keepdim=True)
        res[f"top{elem_k}"] = round((correct_k.item() / max(batch_size, 1)) * 100, 2)
    return res

def evaluate_with_confidence_rejection(logits, targets, threshold=0.40):
    """
    Evaluates predictions with confidence rejection gate tau.
    Returns:
    - raw_top1 (%)
    - raw_top5 (%)
    - acceptance_rate (%)
    - rejection_rate (%)
    - accepted_top1_acc (%)
    """
    probs = torch.softmax(logits, dim=-1)
    max_probs, preds = torch.max(probs, dim=-1)

    batch_size = targets.size(0)
    topk = calculate_topk_accuracy(logits, targets, k=(1, 5))

    accepted_mask = max_probs >= threshold
    num_accepted = accepted_mask.sum().item()
    num_rejected = batch_size - num_accepted

    acceptance_rate = round((num_accepted / max(batch_size, 1)) * 100, 2)
    rejection_rate = round((num_rejected / max(batch_size, 1)) * 100, 2)

    if num_accepted > 0:
        accepted_preds = preds[accepted_mask]
        accepted_targets = targets[accepted_mask]
        accepted_correct = (accepted_preds == accepted_targets).sum().item()
        accepted_top1_acc = round((accepted_correct / num_accepted) * 100, 2)
    else:
        accepted_top1_acc = 0.0

    return {
        "raw_top1": topk["top1"],
        "raw_top5": topk["top5"],
        "confidence_threshold": threshold,
        "acceptance_rate": acceptance_rate,
        "rejection_rate": rejection_rate,
        "accepted_top1_acc": accepted_top1_acc,
        "total_samples": batch_size,
        "accepted_samples": num_accepted,
        "rejected_samples": num_rejected
    }
