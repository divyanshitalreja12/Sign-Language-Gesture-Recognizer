"""Standalone research plots and tabular training histories."""

import csv
from pathlib import Path


def training_plots(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    history = report["history"]
    with (output / "learning_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [r["epoch"] for r in history]
    role = "Training sanity" if report["config"]["stage"] == "sanity" else "Validation"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Training")
    axes[0].plot(epochs, [r["validation_loss"] for r in history], label=role)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Learning curves")
    axes[0].legend()
    axes[1].plot(epochs, [100 * r["validation_top1"] for r in history])
    axes[1].set(xlabel="Epoch", ylabel="Top-1 (%)", ylim=(0, 100), title=role + " accuracy")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    metrics = report["best_validation"]
    lines = [
        "# Training experiment",
        "",
        f"Evaluation role: **{role}**.",
        f"Stage: {report['config']['stage']}; frames: {report['config']['frames']}; seed: {report['config']['seed']}.",
        f"Best {role.lower()} Top-1: **{metrics['top1']:.2%}**; Top-5: **{metrics['top5']:.2%}**.",
        f"Training examples: {report['training_samples']}; evaluation examples: {report['validation_samples']}.",
        f"Dataset fingerprint: `{report['dataset_fingerprint']}`.",
        "",
        "![Learning curves](learning_curves.png)",
        "",
        "This report contains no official test-set or webcam accuracy.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
