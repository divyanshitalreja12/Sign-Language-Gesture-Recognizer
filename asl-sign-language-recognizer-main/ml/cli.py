"""Command-line entry point. Data acquisition does not import PyTorch."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local WLASL-100 experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("metadata", help="Fetch pinned official metadata and validate 100 labels")
    p.add_argument("--root", default="data/wlasl100")
    p = sub.add_parser("acquire", help="Selectively acquire official WLASL-100 videos")
    p.add_argument("--root", default="data/wlasl100")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--host-failure-limit", type=int, default=5)
    p.add_argument("--retry-failed", action="store_true")
    p = sub.add_parser("acquire-mirror", help="Recover missing official IDs from a pinned processed-video mirror")
    p.add_argument("--root", default="data/wlasl100")
    p.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("acquire-archives", help="Recover missing IDs from verified WLASL-100-only archives")
    p.add_argument("--root", default="data/wlasl100")
    p = sub.add_parser("audit", help="Decode videos and account for every official sample")
    p.add_argument("--root", default="data/wlasl100")
    p.add_argument("--videos", help="Existing videos named by official video ID")
    p.add_argument("--kind", choices=["pretrimmed", "original"], default="pretrimmed")
    p.add_argument("--output", default="reports/dataset")
    p = sub.add_parser("features", help="Cache frozen features for training and validation only")
    p.add_argument("--manifest", default="reports/dataset/manifest.json")
    p.add_argument("--frames", type=int, choices=[16, 32], default=16)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--views", type=int, default=3)
    p = sub.add_parser("train", help="Run a gated sanity, frozen, or fine-tuning experiment")
    p.add_argument("--manifest", default="reports/dataset/manifest.json")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--sanity-report")
    p.add_argument("--initialize")
    p.add_argument("--resume")
    p.add_argument("--seed", type=int)
    p.add_argument("--frame-gate")
    for name, help_text in [("evaluate", "Evaluate validation data; does not expose test selection"),
                            ("calibrate", "Fit calibration from validation, never test")]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--manifest", default="reports/dataset/manifest.json")
        p.add_argument("--output", required=True)
        p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
        if name == "calibrate":
            p.add_argument("--webcam-manifest")
    p = sub.add_parser("freeze-release", help="Freeze three seeds and validation-selected application checkpoint")
    p.add_argument("--checkpoints", nargs=3, required=True)
    p.add_argument("--calibrations", nargs=3, required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("test-release", help="Final test evaluation of a frozen release")
    p.add_argument("--release", required=True)
    p.add_argument("--manifest", default="reports/dataset/manifest.json")
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p = sub.add_parser("export", help="Package the validation-selected model and calibration")
    p.add_argument("--release", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("export-preview", help="Package a calibrated validation checkpoint while final training continues")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("predict", help="Predict with a real exported model")
    p.add_argument("--artifact", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p = sub.add_parser("webcam-audit", help="Import verified labeled recordings and check participant separation")
    p.add_argument("--csv-path", required=True)
    p.add_argument("--labels-path", default="data/wlasl100/metadata/label_map.json")
    p.add_argument("--output", required=True)
    p = sub.add_parser("evaluate-webcam", help="Report held-out webcam accuracy and per-signer results")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--webcam-manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p = sub.add_parser("benchmark", help="Measure CPU/MPS decode-plus-inference median and p95")
    p.add_argument("--artifact", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=10)
    p = sub.add_parser("run-experiments", help="Run/resume the gated baseline-to-release progression")
    p.add_argument("--manifest", default="reports/dataset/manifest.json")
    p.add_argument("--output", default="artifacts/experiments")
    p.add_argument("--webcam-manifest")
    p = sub.add_parser("start-training", help="Start/resume the progression as a persistent local worker")
    p.add_argument("--manifest", default="reports/dataset/manifest.json")
    p.add_argument("--output", default="artifacts/experiments")
    p.add_argument("--webcam-manifest")
    p = sub.add_parser("status", help="Inspect local training worker status and current epoch progress")
    p.add_argument("--output", default="artifacts/experiments")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command in {"metadata", "acquire", "audit", "acquire-mirror", "acquire-archives"}:
        from . import data
        functions = {"metadata": data.fetch_metadata, "acquire": data.acquire, "audit": data.audit,
                     "acquire-mirror": data.acquire_mirror, "acquire-archives": data.acquire_archives}
    elif command in {"train", "features"}:
        from . import train
        functions = {"train": train.train, "features": train.extract_features}
    elif command in {"start-training", "status"}:
        from .jobs import start_training, status
        functions = {"start-training": start_training, "status": status}
    elif command == "run-experiments":
        from .experiments import run_experiments
        functions = {"run-experiments": run_experiments}
    else:
        from . import evaluate
        functions = {"evaluate": evaluate.evaluate, "calibrate": evaluate.calibrate,
                     "freeze-release": evaluate.freeze_release, "test-release": evaluate.test_release,
                     "export": evaluate.export_model, "export-preview": evaluate.export_preview,
                     "predict": evaluate.predict,
                     "benchmark": evaluate.benchmark,
                     "webcam-audit": evaluate.webcam_audit, "evaluate-webcam": evaluate.evaluate_webcam}
    try:
        result = functions[command](**args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        parser.exit(2, f"Blocked: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
