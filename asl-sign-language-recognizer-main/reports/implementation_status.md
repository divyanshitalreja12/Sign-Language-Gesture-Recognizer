# Implementation status

Recorded on 7 October 2026. For live training progress, run **`.venv/bin/asl status`**; this document is a milestone snapshot.

## Implemented

- Python 3.11 environment and pinned dependency lock.
- Revision-pinned metadata, official vocabulary mapping, original-source downloads, processed-video recovery, and compact WLASL-100 archive import.
- Full video audit with hashes, decoding checks, missing/corrupt accounting, source overlap, signer overlap, and explicit training exclusions.
- Shared preprocessing and the agreed ImageNet MobileNetV2 → two-layer LSTM → classifier architecture.
- Frozen-feature training, limited CNN fine-tuning, validation-gated 32-frame experiments, same-seed initialization, three-seed confirmation, and resumable checkpoints.
- Validation-only calibration, frozen release selection, test metrics, model export, CLI prediction, and CPU/MPS latency benchmarking.
- Webcam manifest import, participant separation, per-signer accuracy, and confidence-rejection reporting.
- Persistent local training worker, progress files, learning curves, and reproduction instructions.
- FastAPI health, vocabulary, metrics, training, and temporary-upload prediction endpoints.
- Responsive React website with webcam recording, upload, model readiness, Top-5/rejection results, live training, validation metrics, and vocabulary search.

## Actual data recovered and audited

| Partition | Official examples | Decodable examples | Used for training |
|---|---:|---:|---:|
| Train | 1,442 | 1,442 | 1,435 |
| Validation | 338 | 338 | 0 |
| Test | 258 | 258 | 0 |

All **2,038** official video IDs are present and decodable. All **100** classes retain training examples. Seven training clips were byte-identical to clips in official held-out partitions; only the training copies were excluded. Their original split assignments remain unchanged. Validation and test membership are complete and unchanged.

The audit also identifies **72 signer IDs spanning official partitions**. This is the official WLASL split, not a verified signer-independent evaluation.

Evidence:

- [Dataset audit](dataset/audit.md)
- [Detailed audit and coverage](dataset/audit.json)
- [Every sample and its provenance](dataset/manifest.json)
- [Explicit training duplicate exclusions](dataset/training_exclusions.json)

The data came from reachable original sources, a revision-pinned Voxel51 mirror, and a revision-pinned aipieces WLASL-100 archive. Acquisition provenance and hashes are embedded in the manifest. The full WLASL-2000 video collection was not downloaded.

## Measured learning check

The final cleaned-manifest sanity run used **10 real training clips across five classes**, with augmentation disabled. It reached **100% training accuracy in eight epochs** on MPS. This passes the ≥95% pipeline gate; it is not WLASL test accuracy or evidence of recognition on unseen signers.

The completed frozen 16-frame Seed 17 baseline reached **21.60% validation Top-1** and **43.79% validation Top-5**. It is a validation result, not official test or webcam accuracy. The fine-tuned 16-frame run is in progress. The worker will use validation for selection, then freeze the three-seed release before test evaluation. No official test accuracy has been claimed at this milestone.

The worker encountered the project's 4 GiB free-space guard during its first fine-tuning validation pass. Only the disposable project feature cache was cleared, recovering about 366 MiB, and the resumable worker was restarted. No dataset, checkpoint, report, or unrelated user file was removed.

```sh
.venv/bin/asl status
tail -f artifacts/experiments/training.log
```

Live artifacts are under `artifacts/experiments/`: `job.json`, `status.json`, per-run `progress.json`, checkpoints, reports, and learning-curve plots. An interrupted or failed worker records its state. Resume with `.venv/bin/asl start-training` after resolving any recorded error; completed compatible stages are reused.

## Verification and remaining work

Automated tests cover dataset mapping and exclusions, archive checksums, frame-count corrections, sampling/RGB consistency, gradient isolation, checkpoint/optimizer resume, metrics, calibration, release selection, model export, rejection, artifact tampering, and CPU/MPS prediction parity.

The latest checks passed **38 tests** in total: the 37-test full suite plus the new incompatible-artifact API case. Coverage includes API readiness, vocabulary, media validation, temporary-file cleanup, and HTTP 503 behavior for damaged model artifacts. [Test output](test_results.txt) contains the earlier recorded run; the latest terminal runs had only third-party deprecation warnings and no failures.

Full training, fine-tuning, three-seed confirmation, final calibration/test results, and model export remain **in progress**, not completed results. The PRD targets are objectives, not guarantees.

The user confirmed webcam recordings **have not been recorded yet**. Webcam accuracy is therefore unverified and remains pending real labeled recordings. The CSV format and evaluation commands are in the [README](../README.md).

The website is live locally at `http://localhost:5134`, with FastAPI at `http://localhost:8010`. Webcam capture, upload, and validation-preview recognition are available now. HTTP 503 is returned only when neither the provisional nor final artifact is available or when an artifact fails validation. Authentication, deployment, and custom-sign functionality remain outside the current scope.

An interim validation-preview model is now exported from the completed frozen baseline, so website recognition is operational while fine-tuning continues. It uses validation-fitted temperature `2.3556`. The 80%-accuracy-at-50%-coverage rejection objective was not achievable: the required fallback threshold `0.40` accepts about 5.0% of validation samples at 70.6% accepted accuracy. The UI labels this model as provisional and continues to display Top-5 probabilities when a clip is rejected. The final three-seed artifact will automatically replace this preview.
