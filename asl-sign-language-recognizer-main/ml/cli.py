"""Command-line entry point. Data acquisition does not import PyTorch."""

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local WLASL-100 experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    command_parser = sub.add_parser(
        "metadata", help="Fetch pinned official metadata and validate 100 labels"
    )
    command_parser.add_argument("--root", default="data/wlasl100")
    command_parser = sub.add_parser("acquire", help="Selectively acquire official WLASL-100 videos")
    command_parser.add_argument("--root", default="data/wlasl100")
    command_parser.add_argument("--limit", type=int)
    command_parser.add_argument("--workers", type=int, default=3)
    command_parser.add_argument("--host-failure-limit", type=int, default=5)
    command_parser.add_argument("--retry-failed", action="store_true")
    command_parser = sub.add_parser(
        "acquire-mirror", help="Recover missing official IDs from a pinned processed-video mirror"
    )
    command_parser.add_argument("--root", default="data/wlasl100")
    command_parser.add_argument("--workers", type=int, default=3)
    command_parser = sub.add_parser(
        "acquire-archives", help="Recover missing IDs from verified WLASL-100-only archives"
    )
    command_parser.add_argument("--root", default="data/wlasl100")
    command_parser = sub.add_parser(
        "audit", help="Decode videos and account for every official sample"
    )
    command_parser.add_argument("--root", default="data/wlasl100")
    command_parser.add_argument("--videos", help="Existing videos named by official video ID")
    command_parser.add_argument("--kind", choices=["pretrimmed", "original"], default="pretrimmed")
    command_parser.add_argument("--output", default="reports/dataset")
    command_parser = sub.add_parser(
        "features", help="Cache frozen features for training and validation only"
    )
    command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    command_parser.add_argument("--frames", type=int, choices=[16, 32], default=16)
    command_parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    command_parser.add_argument("--seed", type=int, default=17)
    command_parser.add_argument("--views", type=int, default=3)
    command_parser = sub.add_parser(
        "train", help="Run a gated sanity, frozen, or fine-tuning experiment"
    )
    command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    command_parser.add_argument("--config", required=True)
    command_parser.add_argument("--output", required=True)
    command_parser.add_argument("--sanity-report")
    command_parser.add_argument("--initialize")
    command_parser.add_argument("--resume")
    command_parser.add_argument("--seed", type=int)
    command_parser.add_argument("--frame-gate")
    for name, help_text in [
        ("evaluate", "Evaluate validation data; does not expose test selection"),
        ("calibrate", "Fit calibration from validation, never test"),
    ]:
        command_parser = sub.add_parser(name, help=help_text)
        command_parser.add_argument("--checkpoint", required=True)
        command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
        command_parser.add_argument("--output", required=True)
        command_parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
        if name == "calibrate":
            command_parser.add_argument("--webcam-manifest")
    command_parser = sub.add_parser(
        "freeze-release", help="Freeze three seeds and validation-selected application checkpoint"
    )
    command_parser.add_argument("--checkpoints", nargs=3, required=True)
    command_parser.add_argument("--calibrations", nargs=3, required=True)
    command_parser.add_argument("--output", required=True)
    command_parser = sub.add_parser(
        "test-release", help="Final test evaluation of a frozen release"
    )
    command_parser.add_argument("--release", required=True)
    command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    command_parser.add_argument("--output", required=True)
    command_parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    command_parser = sub.add_parser(
        "export", help="Package the validation-selected model and calibration"
    )
    command_parser.add_argument("--release", required=True)
    command_parser.add_argument("--output", required=True)
    command_parser = sub.add_parser(
        "export-preview",
        help="Package a calibrated validation checkpoint while final training continues",
    )
    command_parser.add_argument("--checkpoint", required=True)
    command_parser.add_argument("--calibration", required=True)
    command_parser.add_argument("--output", required=True)
    command_parser = sub.add_parser("predict", help="Predict with a real exported model")
    command_parser.add_argument("--artifact", required=True)
    command_parser.add_argument("--video", required=True)
    command_parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    command_parser = sub.add_parser(
        "webcam-audit", help="Import verified labeled recordings and check participant separation"
    )
    command_parser.add_argument("--csv-path", required=True)
    command_parser.add_argument("--labels-path", default="data/wlasl100/metadata/label_map.json")
    command_parser.add_argument("--output", required=True)
    command_parser = sub.add_parser(
        "evaluate-webcam", help="Report held-out webcam accuracy and per-signer results"
    )
    command_parser.add_argument("--checkpoint", required=True)
    command_parser.add_argument("--calibration", required=True)
    command_parser.add_argument("--webcam-manifest", required=True)
    command_parser.add_argument("--output", required=True)
    command_parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    command_parser = sub.add_parser(
        "benchmark", help="Measure CPU/MPS decode-plus-inference median and p95"
    )
    command_parser.add_argument("--artifact", required=True)
    command_parser.add_argument("--video", required=True)
    command_parser.add_argument("--output", required=True)
    command_parser.add_argument("--repeats", type=int, default=10)
    command_parser = sub.add_parser(
        "run-experiments", help="Run/resume the gated baseline-to-release progression"
    )
    command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    command_parser.add_argument("--output", default="artifacts/experiments")
    command_parser.add_argument("--webcam-manifest")
    command_parser = sub.add_parser(
        "start-training", help="Start/resume the progression as a persistent local worker"
    )
    command_parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    command_parser.add_argument("--output", default="artifacts/experiments")
    command_parser.add_argument("--webcam-manifest")
    command_parser = sub.add_parser(
        "status", help="Inspect local training worker status and current epoch progress"
    )
    command_parser.add_argument("--output", default="artifacts/experiments")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command in {"metadata", "acquire", "audit", "acquire-mirror", "acquire-archives"}:
        from . import data

        functions = {
            "metadata": data.fetch_metadata,
            "acquire": data.acquire,
            "audit": data.audit,
            "acquire-mirror": data.acquire_mirror,
            "acquire-archives": data.acquire_archives,
        }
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

        functions = {
            "evaluate": evaluate.evaluate,
            "calibrate": evaluate.calibrate,
            "freeze-release": evaluate.freeze_release,
            "test-release": evaluate.test_release,
            "export": evaluate.export_model,
            "export-preview": evaluate.export_preview,
            "predict": evaluate.predict,
            "benchmark": evaluate.benchmark,
            "webcam-audit": evaluate.webcam_audit,
            "evaluate-webcam": evaluate.evaluate_webcam,
        }
    try:
        result = functions[command](**args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        parser.exit(2, f"Blocked: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
