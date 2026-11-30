"""Run the agreed progression without selecting configurations from test results."""

from pathlib import Path

from ..io import load_manifest, read_json, write_json
from ..metrics import selection_key
from ..video import PREPROCESS
from .evaluation import benchmark, calibrate, evaluate_webcam
from .release import export_model, freeze_release, test_release
from .training import train


def run_experiments(
    manifest="reports/dataset/manifest.json", output="artifacts/experiments", webcam_manifest=None
):
    manifest = str(Path(manifest).resolve())
    dataset = load_manifest(manifest)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    config_root = Path(__file__).resolve().parents[2] / "configs"
    sanity_path = root / "sanity/report.json"

    def run(name, config, initialize=None, gate=None):
        dest = root / name
        cfg_path = root / "configs" / (name + ".json")
        write_json(
            root / "status.json",
            {
                "state": "training",
                "current_run": name,
                "progress": str(dest / "progress.json"),
                "dataset_fingerprint": dataset["fingerprint"],
            },
        )
        write_json(cfg_path, config)
        if (dest / "report.json").exists():
            previous = read_json(dest / "report.json")
            if (
                previous["dataset_fingerprint"] != dataset["fingerprint"]
                or previous["config"] != config
                or previous.get("preprocessing") != PREPROCESS
            ):
                raise ValueError(
                    "Existing experiment has a different dataset/configuration; choose a new output directory"
                )
            if previous["status"] == "complete":
                return dest
        resume = dest / "latest.pt"
        train(
            manifest,
            cfg_path,
            dest,
            sanity_report=str(sanity_path) if config["stage"] != "sanity" else None,
            initialize=str(initialize) if initialize and not resume.exists() else None,
            resume=str(resume) if resume.exists() else None,
            frame_gate=str(gate) if gate else None,
        )
        if read_json(dest / "report.json")["status"] != "complete":
            raise ValueError("Experiment interrupted; rerun run-experiments to resume")
        return dest

    sanity = run("sanity", read_json(config_root / "sanity.json"))
    if not read_json(sanity / "report.json")["sanity_passed"]:
        raise ValueError(
            "Five-class sanity gate did not reach 95%; inspect the pipeline before full training"
        )
    baseline_cfg = read_json(config_root / "baseline.json")
    fine_cfg = read_json(config_root / "finetune.json")
    baseline = run("frozen-16-seed17", baseline_cfg)
    fine = run("finetune-16-seed17", fine_cfg, baseline / "best.pt")
    candidates = [baseline, fine]

    def score(path):
        return selection_key(read_json(path / "report.json")["best_validation"])

    best16 = max(candidates, key=score)
    report16 = read_json(best16 / "report.json")
    gate = None
    if report16["best_validation"]["top1"] >= 0.2:
        cfg32 = {**report16["config"], "frames": 32}
        gate = best16 / "report.json"
        candidate32 = run(
            f"{cfg32['stage']}-32-seed17",
            cfg32,
            baseline / "best.pt" if cfg32["stage"] == "finetune" else None,
            gate,
        )
        candidates.append(candidate32)
    winner = max(candidates, key=score)
    winner_cfg = read_json(winner / "report.json")["config"]
    write_json(
        root / "comparison.json",
        {
            "selection": "Validation only",
            "winner": str(winner),
            "32_frame_experiment_run": len(candidates) == 3,
            "candidates": [
                {
                    "run": str(c),
                    "config": read_json(c / "report.json")["config"],
                    "metrics": read_json(c / "report.json")["best_validation"],
                }
                for c in candidates
            ],
        },
    )
    selected_runs = [winner]
    for seed in (42, 123):
        initialize = None
        if winner_cfg["stage"] == "finetune":
            prerequisite = run(f"frozen-16-seed{seed}", {**baseline_cfg, "seed": seed})
            initialize = prerequisite / "best.pt"
        selected_runs.append(
            run(
                f"{winner_cfg['stage']}-{winner_cfg['frames']}-seed{seed}",
                {**winner_cfg, "seed": seed},
                initialize,
                gate if winner_cfg["frames"] == 32 else None,
            )
        )
    checkpoints, calibrations = [], []
    for run_path in selected_runs:
        checkpoint, calibration = run_path / "best.pt", run_path / "calibration.json"
        if not calibration.exists():
            calibrate(str(checkpoint), manifest, str(calibration), webcam_manifest=webcam_manifest)
        checkpoints.append(str(checkpoint))
        calibrations.append(str(calibration))
    release = root / "release.json"
    if not release.exists():
        freeze_release(checkpoints, calibrations, str(release))
    test_report = root / "test_report.json"
    if not test_report.exists():
        test_release(str(release), manifest, str(test_report))
    artifact = root / "model"
    if not (artifact / "artifact.json").exists():
        export_model(str(release), str(artifact))
    if not (root / "latency.json").exists():
        probe = next(
            r
            for r in dataset["samples"]
            if r["split"] == "val" and r["status"] == "usable" and r["kind"] == "pretrimmed"
        )
        benchmark(str(artifact), probe["path"], str(root / "latency.json"))
    webcam_status = "pending labeled recordings"
    if webcam_manifest:
        lock = read_json(release)
        entry = next(
            e for e in lock["entries"] if e["sha256"] == lock["application_checkpoint_sha256"]
        )
        webcam_output = root / "webcam_report.json"
        if not webcam_output.exists():
            evaluate_webcam(
                entry["checkpoint"], entry["calibration"], webcam_manifest, str(webcam_output)
            )
        webcam_status = "evaluated; scope recorded in webcam_report.json"
    result = {
        "state": "benchmark_complete",
        "artifact": str(artifact),
        "test_report": str(test_report),
        "webcam": webcam_status,
    }
    write_json(root / "status.json", result)
    return result
