"""Persistent local training jobs with a readable status file and exclusive lock."""

import fcntl
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from ..io import read_json, write_json


def start_training(
    manifest="reports/dataset/manifest.json", output="artifacts/experiments", webcam_manifest=None
):
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "training.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A training worker is already running in this output directory")
    args = [sys.executable, "-m", "ml.jobs", str(Path(manifest).resolve()), str(root)]
    if webcam_manifest:
        args.append(str(Path(webcam_manifest).resolve()))
    with (root / "training.log").open("a") as log:
        process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return {
        "pid": process.pid,
        "output": str(root),
        "log": str(root / "training.log"),
        "note": "Worker startup and actual completion are recorded in job.json; use asl status.",
    }


def status(output="artifacts/experiments"):
    root = Path(output)
    job = read_json(root / "job.json") if (root / "job.json").exists() else {"state": "not_started"}
    if job.get("state") == "running":
        try:
            os.kill(job["pid"], 0)
        except ProcessLookupError:
            job["state"] = "stopped_without_completion_record"
    result = {"job": job}
    if (root / "status.json").exists():
        result["experiment"] = read_json(root / "status.json")
        run = result["experiment"].get("current_run")
        if run and (root / run / "progress.json").exists():
            result["progress"] = read_json(root / run / "progress.json")
        if run and (root / run / "report.json").exists():
            report = read_json(root / run / "report.json")
            result["best_validation_top1"] = report["best_validation"]["top1"]
    return result


def worker(manifest, output, webcam_manifest=None):
    root = Path(output)
    with (root / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another training worker already owns this run directory")
        job = {
            "state": "running",
            "pid": os.getpid(),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "manifest": manifest,
            "output": output,
        }
        write_json(root / "job.json", job)
        try:
            from .experiments import run_experiments

            result = run_experiments(manifest, output, webcam_manifest)
            job.update(state="benchmark_complete", result=result)
        except KeyboardInterrupt:
            job.update(
                state="interrupted",
                error="Training interrupted; last completed epoch can be resumed",
            )
        except Exception as exc:
            job.update(state="failed", error=str(exc))
            traceback.print_exc()
        finally:
            job["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(root / "job.json", job)
