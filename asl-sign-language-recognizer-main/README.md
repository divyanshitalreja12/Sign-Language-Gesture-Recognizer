# SignScope

SignScope is an American Sign Language learning and recognition app. Signing Studio classifies isolated signs from webcam recordings or uploads. Learn ASL offers 100 demonstrations across six levels, practice feedback, and progress tracking for signed-in users. Custom Signs trains separate classifiers for recordings in the shared studio. [Open SignScope](https://signscope.duckdns.org/)

The production image includes the MediaPipe landmark model. Standard ASL uses the base recognizer. The offline research workflow also supports MobileNetV2 plus LSTM experiments and calibrated model exports.

## Local setup

Use Python 3.11, Node.js 22, and uv for local development.

```sh
uv venv --python python3.11 .venv
uv pip sync requirements.lock --python .venv/bin/python
uv pip install --no-deps -e . --python .venv/bin/python
npm ci --prefix frontend
```

Start the API and frontend in separate terminals.

```sh
.venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8010
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5134`. Vite forwards `/api` to FastAPI on port 8010. API documentation is available at `http://127.0.0.1:8010/docs`. The default local SQLite database is `data/app.db`. Set `SIGNSCOPE_DATA_DIR` before starting the API to use a separate directory for app data.

## Where code belongs

Start with the [codebase guide](docs/codebase-guide.md) for request walkthroughs and a file and function reference.

| Area | Responsibilities |
| --- | --- |
| `frontend/src/features/` | Accounts, Signing Studio, Learn ASL, Custom Signs, and diagnostics. The app shell owns navigation and app-wide state. |
| `backend/features/` | HTTP routes, request validation, and responses. The backend services own account rules, learning evaluation, and custom training coordination. |
| `backend/database.py` | SQLite access for accounts and learning progress. |
| `ml/inference/` | Load and validate exported artifacts used at runtime. |
| `ml/datasets/` | Pinned WLASL metadata, clip acquisition, and dataset audits. |
| `ml/offline/` | Train models, resume experiments, calibrate scores, and export releases. |

## Checks and formatting

```sh
uv pip install --python .venv/bin/python -r requirements-quality.txt
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files
.venv/bin/python -m pytest
npm --prefix frontend run build
```

For tests with separate application state, set `SIGNSCOPE_DATA_DIR` to a temporary directory before invoking pytest. Run `npm --prefix frontend run format` to format frontend source. CI runs Ruff, ESLint, and Prettier before building and smoke-testing the production image.

## AWS deployment

Push to `main` to run quality checks, build the frontend and API, and test real video inference. The workflow publishes the tested container to ECR and deploys it to EC2 through Systems Manager. The same workflow runs build and test checks on pull
requests. Run **SignScope CI/CD** manually on `main` to redeploy.

- [CI/CD workflow](.github/workflows/deploy.yml) uses the GitHub repository
  variables `SIGNSCOPE_DEPLOY_ROLE_ARN`, `SIGNSCOPE_INSTANCE_ID`, and
  `SIGNSCOPE_APP_URL`. AWS authenticates the workflow with GitHub OIDC and
  a role scoped to `main`.
- [AWS CI stack](deploy/ci-aws.yml) provisions ECR and the deployment and
  instance roles. Attach its `InstanceProfileName` to the app instance. The
  EC2 host needs Docker, AWS CLI, and an online SSM agent.
- [Caddy configuration](deploy/Caddyfile) serves
  [signscope.duckdns.org](https://signscope.duckdns.org/) over HTTPS and
  renews its Let's Encrypt certificate automatically. The hostname's IPv4
  record points to the EC2 Elastic IP. The security group accepts HTTPS on
  TCP 443. Caddy runs with host networking, uses `SIGNSCOPE_PUBLIC_IP` for
  direct-IP access, and persists certificates in the `signscope-tls` volume.
- [EC2 rollout script](scripts/deploy_aws.sh) checks the frontend and API
  before completing the release and restores the previous container if the new
  one fails to start. SQLite, custom recordings, and trained custom models
  persist in `/var/lib/signscope-deploy/state` on the instance.

## Custom signs

Signing Studio starts in **Standard ASL**, which uses the base model. To add
a custom sign, save at least two clips in one recording session. Change your
position or lighting, start a new recording session, and save at least two
more clips. Select **Train custom signs**, then switch Signing Studio to
**Custom signs**. Existing recordings from before session tracking count as
one session.

Training uses a frozen landmark encoder and checks each custom sign against
held-out recordings and ASL reference clips. Adding or deleting recordings
invalidates the previous custom model, and deletion starts a rebuild when
the remaining recordings are ready. The app keeps the base model available
during the rebuild. Custom learning exercises appear once their signs pass
validation.

## Offline experiments

Activate the Python environment before running the `asl` commands below.

```sh
source .venv/bin/activate
asl --help
```

Training device selection lives in each JSON configuration. Evaluation and inference commands also accept `--device cpu`.

### 1. Acquire and audit data

```sh
asl metadata
asl acquire-archives
asl audit
```

Metadata is pinned to WLASL commit `ac00e6be631c1a2a486621b65f202219f3964d6b`. SHA-256 provenance and the dataset's C-UDA document are saved under `data/wlasl100/metadata/`. The project retains the original PDFs in `docs/` unchanged.

The compact archive is the quickest complete acquisition route found during implementation. If it is unavailable or fails validation, use `asl acquire --workers 3` for original sources and `asl acquire-mirror --workers 3` for additional processed clips, then audit again. Original YouTube downloads use the pinned yt-dlp release with a local Node.js runtime; no account cookies are used.

`acquire-mirror` recovers missing IDs from the [Voxel51 processed WLASL mirror](https://huggingface.co/datasets/Voxel51/WLASL), pinned to revision `3cf8daaac08088798f539d62fa511028bf5e6fd0`. It checks each mirror gloss against official metadata and preserves official partitions. Only missing WLASL-100 videos are downloaded, not the full mirror. Mirror URLs, revision, metadata hash, and downloaded file hashes are recorded separately. These clips are already trimmed.

`acquire-archives` fills remaining gaps using the [aipieces WLASL-100 archive](https://huggingface.co/datasets/aipieces/WLASL100), pinned to revision `a708d6b065e79ba6880dbea2618e744a15852bb4`. Its five video shards total about 212 MB and list all 2,038 official IDs. Archive byte counts and available SHA-256 checksums are validated, every folder/gloss is cross-checked against official metadata, and each recovered clip is decoded. Temporary archives are removed after extraction; existing clips are preserved. This is a processed-video source, not an alternative class mapping or split.

The 100 official classes contain **2,038 expected entries**: 1,442 train, 338 validation, 258 test. Official class IDs are joined to gloss metadata, never assigned by sorting filenames. The official metadata contains signer overlap across partitions; this project does **not** call the benchmark signer-independent.

Only these 2,038 clips are requested. Some original links are unavailable. Downloads have time/size/retry bounds, completed-clip resume, an atomic JSON progress log, and a circuit breaker after repeated failures at one host. A deferred clip means it was not attempted after that host repeatedly failed; it is not proof the particular URL is dead. Re-run with `--retry-failed --host-failure-limit 10` to retry failed sources deliberately. Partial byte streams restart; completed clips are reused.

At least 4 GiB free disk space is preserved. Downloads pause before consuming the reserve. Existing user data is never removed. The frozen feature cache is disposable, bounded to 1 GiB, and prunes only its own `.npy` entries.

Import an existing processed WLASL directory without copying it:

```sh
asl audit --videos /absolute/path/to/videos --kind pretrimmed
```

Files must be named by official video IDs (for example `05237.mp4`). Use `--kind original` only for full source recordings needing the annotation interval. Original annotation boundaries are one-indexed and interpreted at their declared FPS; processed clips are never trimmed a second time. The official source convention treats YouTube recordings as originals and other listed URLs as individual clips.

Audit outputs:

- `reports/dataset/manifest.json`: every expected sample, usable/missing/corrupt status, reasons, paths, boundaries, dimensions, hashes, and signer metadata.
- `reports/dataset/audit.json`: class/split coverage, duplicate candidates, source and signer overlap, usable IDs, readiness flags.
- `reports/dataset/audit.md`: readable summary.

The audit marks training copies of byte-identical held-out footage as ineligible and records every exclusion in `training_exclusions.json`. Official split assignments and validation/test membership stay unchanged. The training loader also rejects any remaining exact train/held-out overlap. Report the eligible training count and exclusions alongside benchmark results; this is an explicit data-cleaning difference from an unfiltered literature run. Perceptual hashes identify screening candidates, not proven duplicates. Missing training classes block full 100-class training. Incomplete validation/test coverage is explicitly reported; missing examples are never silently replaced. `--limit` on acquisition is for a bounded download trial, never a new evaluation protocol.

### 2. Prove learning on five classes

```sh
asl train --config configs/sanity.json --output artifacts/sanity
```

This selects the first five official class IDs with at least two usable training examples each and uses two clips per class. There is no augmentation. The gate requires at least 95% accuracy on those **same training clips**, which checks learning ability and is not a recognition benchmark. Selected video IDs are saved with the run.

### 3. Train the baseline, then fine-tune

```sh
asl train --config configs/baseline.json --output artifacts/frozen-16-seed17 \
  --sanity-report artifacts/sanity/report.json

asl train --config configs/finetune.json --output artifacts/finetune-16-seed17 \
  --sanity-report artifacts/sanity/report.json \
  --initialize artifacts/frozen-16-seed17/best.pt
```

Frozen training uses cached CNN embeddings and trains the LSTM/classifier. Three seeded augmentation views are reused cyclically, plus deterministic evaluation features. Cache keys include the actual backbone state, dataset fingerprint, preprocessing version, frame count, clip ID, and augmentation seed.

Fine-tuning reads videos again and trains MobileNet blocks 14 onward plus the recurrent head. Earlier blocks and all batch-normalization running statistics stay fixed. Cached embeddings cannot bypass the updated backbone.

Defaults: AdamW, gradient clipping 1.0, 40 frozen or 25 fine-tuning epochs, early stopping patience eight, and a validation-driven ReduceLROnPlateau scheduler. Frozen batches contain 16 sequences; fine-tuning uses two clips per microbatch accumulated to 16. Loss accumulation handles short final batches by their actual sample count. Processing stays float32.

Each run writes best/latest checkpoints, the exact sample IDs, epoch timings and memory measurements, JSON/Markdown reports, learning-curve CSV, and a PNG plot. The best checkpoint is chosen by validation Top-1, macro recall, then validation loss. The frozen model must initialize fine-tuning with the same seed.

Resume the last **completed epoch** with the identical configuration and dataset:

```sh
asl train --config configs/baseline.json --output artifacts/frozen-16-seed17 \
  --sanity-report artifacts/sanity/report.json \
  --resume artifacts/frozen-16-seed17/latest.pt
```

Ctrl-C preserves the last completed epoch. Optimizer, scheduler, random generators, and progress are restored. Deterministic CPU resume is tested; MPS numerical reproducibility is not promised across different hardware/library versions.

### 4. Run the complete experimental progression

```sh
asl run-experiments --output artifacts/experiments
```

For a long local run that should continue independently of the terminal:

```sh
asl start-training
asl status
tail -f artifacts/experiments/training.log
```

The worker records PID, startup, progress, failures, and completion in JSON files and holds an exclusive lock for its output directory. It does not schedule cloud work or upload recordings. To pause, send `kill -INT <pid>` using the PID from `asl status`; the last completed epoch is resumable with `asl start-training`. Keep the Mac awake and connected to power during sustained training. Do not run a foreground and background experiment against the same output directory simultaneously.

The runner performs/resumes sanity → frozen 16 frames → fine-tuned 16 frames. If the better 16-frame validation result reaches 20%, it tries **one** 32-frame configuration with the winning training recipe. Otherwise it skips 32 frames. It selects using validation only, confirms the winning configuration with seeds **17, 42, 123**, calibrates, freezes a release, evaluates the official test set, and exports the application model.

Fine-tuned confirmation runs first train their corresponding same-seed frozen initialization. This is a training prerequisite, not another architecture search. Existing completed runs are reused only when their configuration and dataset fingerprints match. After dataset changes, use a new run directory and repeat the sanity gate.

The PRD targets are 30% Top-1 and 55% Top-5; 50% Top-1 is aspirational. Results below these values are reported honestly. Three-seed test mean and **sample** standard deviation are reported, without selecting a seed from test results. The application checkpoint is chosen from validation before test evaluation.

Individual commands are also available:

```sh
asl evaluate --checkpoint artifacts/frozen-16-seed17/best.pt --output reports/validation.json
asl calibrate --checkpoint artifacts/frozen-16-seed17/best.pt --output artifacts/calibration.json
```

`evaluate` exposes validation only. Final test evaluation requires `freeze-release` with three matching checkpoints and calibration files, followed by `test-release`. Release locks and existing test reports cannot be overwritten by these commands. Checkpoints/metadata are local trusted project artifacts; do not load unverified third-party model files.

Temperature is fit on WLASL validation logits. Threshold selection targets 80% accepted accuracy at at least 50% acceptance coverage on calibration data. If unattainable, the report labels threshold 0.40 as an **uncalibrated fallback**, even if temperature fitting succeeded. This is confidence-based rejection, not reliable universal unknown-sign detection.

### 5. Webcam evaluation

Labeled recordings must be supplied by actual signers; they cannot be generated as test evidence. The aspirational collection is three signers × 100 signs × three takes, starting with a 10-sign pilot. Smaller collections are valid when their exact scope is reported.

Prepare a CSV with these columns:

```csv
video_id,path,gloss,signer_id,session_id,role,verified,conditions
personA_book_1,clips/personA_book_1.mp4,book,personA,session1,calibration,true,daylight
personB_book_1,clips/personB_book_1.mp4,book,personB,session1,test,true,indoor
personB_idle_1,clips/personB_idle_1.mp4,__negative__,personB,session1,test,true,idle
```

These are format examples, not supplied recordings. Paths are relative to the CSV. Glosses must match official vocabulary entries; use `__negative__` for idle, ordinary-motion, or out-of-vocabulary examples. `verified=true` means the signer has checked the label/performance.

```sh
asl webcam-audit --csv-path /path/to/recordings.csv --output reports/webcam_manifest.json
asl run-experiments --output artifacts/experiments --webcam-manifest reports/webcam_manifest.json
```

Assign calibration/test roles before measuring results. With three signers use one for calibration and two for final evaluation. With only two signers keep both as test participants and use WLASL validation calibration. Calibration and test signers, as well as exact video hashes, must be disjoint. No webcam samples enter model training.

Webcam results include actual clips/classes/signers/sessions, per-signer Top-1, pooled accuracy, signer macro-average and range, accepted accuracy/coverage, and negative false acceptance. Calibration participants are excluded from final evaluation. Results are not extrapolated to unobserved classes or people.

### 6. Predict with the evaluated model

```sh
asl predict --artifact artifacts/experiments/model --video /path/to/sign.mp4
asl benchmark --artifact artifacts/experiments/model --video /path/to/sign.mp4 \
  --output reports/latency.json
```

To enable local website testing while the final three-seed sequence is still running, package a completed validation checkpoint separately:

```sh
asl calibrate --checkpoint artifacts/experiments/frozen-16-seed17/best.pt \
  --output artifacts/experiments/frozen-16-seed17/calibration.json
asl export-preview --checkpoint artifacts/experiments/frozen-16-seed17/best.pt \
  --calibration artifacts/experiments/frozen-16-seed17/calibration.json \
  --output artifacts/experiments/preview-model
```

The website labels this as a validation preview and shows its validation accuracy. It is not presented as the final benchmark model. `artifacts/experiments/model` always takes precedence as soon as the final runner exports it.

Exports contain weights, labels, preprocessing settings, calibration, release identity, and file checksums. Prediction refuses incompatible or damaged artifacts. The result contains `rejected`, `threshold`, nullable `top1`, `top5`, `latency_ms`, and `model_version`. No random-weight fallback is served.

The benchmark reports CPU and, where supported, MPS median/p95 latency over ten repetitions after two warmups. It includes decoding, preprocessing, transfer, inference, and softmax; model-loading time is excluded. The experiment runner produces this report automatically using a validation clip.

To create a temporary public HTTPS URL for the local website:

```sh
./scripts/start-public-tunnel.sh 5134
```

The script uses Antigravity's tunnel CLI when present and otherwise uses the compatible Cursor tunnel already installed on this Mac. It does not modify either signed application bundle. The terminal prints the generated `https://...devtunnels.ms/` address and must remain open while the site is public.

The deployed Diagnostics page reports WLASL test metrics. The webcam evaluation commands above report their separately collected clips, participants, and conditions.

## References and limitations

- [Official WLASL repository and dataset terms](https://github.com/dxli94/WLASL)
- [WLASL paper](https://arxiv.org/abs/1910.11006)
- [LRCN grounding paper](https://arxiv.org/abs/1411.4389)

Dataset completion depends on source availability. Webcam assessment depends on correctly labeled recordings from participants. A tiny-sample overfit, passing tests, or successful software execution is never reported as WLASL or real-world accuracy. Current measured progress and remaining dependencies are recorded in `reports/implementation_status.md`.
