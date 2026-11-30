"""Read-only project state used by the API and website."""

from pathlib import Path

from ml.io import read_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_ROOT = PROJECT_ROOT / "artifacts/experiments"
MODEL_ROOT = EXPERIMENT_ROOT / "model"
PREVIEW_MODEL_ROOT = EXPERIMENT_ROOT / "preview-model"
AUDIT_PATH = PROJECT_ROOT / "reports/dataset/audit.json"
LABELS_PATH = PROJECT_ROOT / "data/wlasl100/metadata/label_map.json"
LANDMARK_REPORT_PATH = PROJECT_ROOT / "artifacts/landmarks/report.json"


def optional_json(path: Path):
    try:
        return read_json(path)
    except (FileNotFoundError, ValueError):
        return None


def training_state():
    job = optional_json(EXPERIMENT_ROOT / "job.json")
    experiment = optional_json(EXPERIMENT_ROOT / "status.json")
    current_run = experiment.get("current_run") if experiment else None
    progress = (
        optional_json(EXPERIMENT_ROOT / current_run / "progress.json") if current_run else None
    )
    report = optional_json(EXPERIMENT_ROOT / current_run / "report.json") if current_run else None
    return {
        "job": job,
        "experiment": experiment,
        "progress": progress,
        "report": report,
    }


def public_metrics():
    state = training_state()
    audit = optional_json(AUDIT_PATH)
    test = optional_json(EXPERIMENT_ROOT / "test_report.json")
    latency = optional_json(EXPERIMENT_ROOT / "latency.json")
    comparison = optional_json(EXPERIMENT_ROOT / "comparison.json")
    landmark_report = optional_json(LANDMARK_REPORT_PATH)
    validation_runs = []
    if EXPERIMENT_ROOT.exists():
        for report_path in sorted(EXPERIMENT_ROOT.glob("*/report.json")):
            report = optional_json(report_path)
            result = report.get("best_validation") if report else None
            if result and report_path.parent.name != "sanity":
                validation_runs.append(
                    {
                        "run": report_path.parent.name,
                        "top1": result.get("top1"),
                        "top5": result.get("top5"),
                        "macro_recall": result.get("macro_recall"),
                        "macro_f1": result.get("macro_f1"),
                        "loss": result.get("loss"),
                        "samples": result.get("samples"),
                    }
                )
    return {
        **state,
        "dataset": {
            "counts": audit.get("counts") if audit else None,
            "training_eligible": audit.get("training_eligible_count") if audit else None,
            "duplicate_exclusions": len(audit.get("training_exclusions", [])) if audit else None,
            "complete": audit.get("evaluation_complete") if audit else False,
            "protocol": audit.get("protocol") if audit else None,
        },
        "comparison": comparison,
        "validation_runs": validation_runs,
        "landmark_benchmark": {
            "test_top1": landmark_report.get("test_top1"),
            "test_top5": landmark_report.get("test_top5"),
        }
        if landmark_report
        else None,
        "test": test,
        "latency": latency,
        "targets": {"top1": 0.30, "top5": 0.55, "stretch_top1": 0.50},
        "webcam_evaluation": "pending_recordings",
    }
