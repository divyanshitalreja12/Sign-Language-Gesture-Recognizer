# How the SignScope codebase works

Start with one action in the browser, such as uploading a sign or opening a lesson. Follow the request from React to FastAPI, then to the service that owns the operation and the model or storage it uses. The walkthrough below explains those paths. The file and function reference lets you trace the symbols in your editor as you read.

## Read the application from the outside in

SignScope has two entry points for different kinds of work. `backend.app:app` serves the web application and API. `asl`, installed through the Python project, runs offline dataset, training, and evaluation commands. Production serves the compiled frontend from FastAPI. During development, Vite serves React and forwards `/api` requests to FastAPI.

```mermaid
flowchart TD
    Browser["React in the browser"] --> API["FastAPI feature routes"]
    API --> Accounts["Account service"]
    API --> Practice["Learning attempt service"]
    API --> Custom["Custom sign service"]
    API --> Predictor["Predictor"]
    Accounts --> SQLite["SQLite accounts and progress"]
    Practice --> SQLite
    Practice --> Predictor
    Predictor --> Encoder["Landmark extraction and inference"]
    Predictor --> Artifact["Optional CNN-LSTM export"]
    Custom --> Store["Recordings and versioned custom heads"]
    Predictor --> Store
    CLI["Offline asl CLI"] --> WLASL["WLASL acquisition and audit"]
    WLASL --> Training["Training and validation"]
    Training --> Release["Calibration and release export"]
    Release --> Artifact
```

Open [README.md](../README.md) for setup, then look at [main.jsx](../frontend/src/main.jsx), [App.jsx](../frontend/src/App.jsx), and [app.py](../backend/app.py). The frontend app shell chooses what to render and refreshes the server status. The FastAPI entry point constructs one set of services, registers the route modules, and mounts the built frontend. A route receives its dependencies from that application. Tests can supply an isolated set of services using the same factory.

## Follow the main workflows

### Accounts and progress

The account modal sends JSON to the register or login route. The account service normalizes usernames and email addresses, validates registration fields, and delegates persistence to the SQLite adapter. Password hashing uses PBKDF2 with a per-account salt. A successful response carries a signed token and account details. The browser stores the token and sends it as a Bearer credential when requesting the profile or learning progress. The shell uses the active token to discard profile responses that belong to an earlier session.

The database stores users, per-user sign progress, and a table reserved for user custom-sign metadata. The shared Custom Signs studio reads its recordings from the filesystem. SQLite stores a user's learning attempts and achievements. For a successful attempt, progress records the best score and can add XP. Mastered status is retained on later attempts. Change account rules in the account service and SQL in the database adapter.

### Standard ASL video recognition

Signing Studio prepares a video from a file upload or the browser's MediaRecorder. `POST /api/v1/predict` checks model readiness and the video type, buffers the upload with a 50 MB limit, and passes the temporary file to the predictor. It removes the file after inference. The backend predictor loads the available model artifacts and builds the API result.

The landmark route decodes the clip and samples its frames within the interactive bounds. It preprocesses frames for MediaPipe, then extracts 21 points from each hand and seven upper-body points. Normalization makes coordinates relative to the shoulders. Temporal resampling standardizes the sequence length. The enhanced representation adds motion, hand shape, and relative distances before the landmark classifier computes scores. The response includes the ranked guesses, a rejection flag, and timing. The predictor can also load a calibrated CNN-LSTM export when one is available. It checks the artifact checksum and vocabulary before use.

The reusable MediaPipe tracker maintains frame history inside its process. For reproducible comparisons, give each worker the same clip order across runs. The model checkpoint, input files, and software versions also need to match.

### Learn ASL and practice feedback

The curriculum route returns six standard levels and adds validated custom lessons when appropriate. The bundled mapping associates each standard gloss with the reviewed clip. The reference route streams the corresponding video and accepts range requests. The React learning feature selects a level and a lesson, opens the demonstration, and optionally records a practice attempt.

The learning route scores the target sign using the appropriate recognition mode. Prediction and kinematic feedback share a cached landmark extraction for that request. Kinematics describe observations such as hand visibility, activity, position, and movement. For signed-in users the service writes progress after checking that a custom model revision is still current. Guest attempts return feedback directly. The [lesson audit](../reports/learn_asl_audit.csv) records the handshape and movement reviewed for each demonstration.

### Custom signs and training

The custom studio asks for at least two clips in each of two recording sessions. Each upload records its session, saves the accepted video and extracted landmarks, and updates the sign listing. The frontend polls the trainer's status to show progress. The trainer holds the base encoder fixed and uses its embeddings to fit a separate classifier for each eligible sign. It compares a held-out recording session with ASL examples and other custom signs when applicable.

A **revision** identifies the current recording set. The saved model also records the base checkpoint identity. The store uses both identities when activating a model. If a sign is deleted during training, the service invalidates the artifact, discards the stale training result, and starts training again when the remaining signs qualify. Custom inference is selected explicitly in Signing Studio. This keeps standard classifications separate from custom labels.

### Offline experiments and releases

The WLASL tools fetch pinned metadata, then match files to official video IDs. The audit records decoding outcomes and split membership. It can mark exact copies of held-out videos ineligible for training. The training runner uses the audited data to prepare features, run sanity and full experiments, and save resumable checkpoints. It selects configurations and fits calibration on validation data. It freezes a release before running the official test evaluation.

Run `asl --help` for the command list. Read [cli.py](../ml/cli.py) to find the arguments and their dispatch targets. Import and command wrappers at the top of `ml/` keep established entry points usable. The implementations for acquisition, offline training, and artifact loading live in their own packages.

### AWS and persistent data

GitHub Actions runs quality checks, builds the Docker test target, runs pytest, builds the production image, and smoke-tests a real video request. On `main`, GitHub OIDC provides AWS deployment credentials. The release publishes an image to ECR by digest and invokes the EC2 deployment script over Systems Manager. Caddy serves HTTPS in front of the app. EC2 mounts `/var/lib/signscope-deploy/state` into the container at `/var/lib/signscope`, where the app reads and writes SQLite, recordings, and trained custom models. The rollout checks readiness and restores the prior running container if startup fails.

## Exercises for learning the code

1. Open the browser network panel and sign in with a local test account. Find the login response, then follow the Bearer request to the profile route and the SQLite lookup.
2. Open the Candy lesson and find its reference request. Trace the lesson ID from the curriculum metadata through the resolver to the MP4.
3. Upload a known sign in Signing Studio and follow the file from the React handler through the bounded upload and model response. In the JSON, compare the first result with the list of five guesses and the rejection status.
4. Read the custom deletion tests while following the store revision checks. Find the lock that protects publishing a trained artifact and the follow-up check that prevents applying a stale result.

## File and function reference

Symbol names are relative to their file. A dot shows a method or a function defined inside another function. The notes for enclosing functions describe inline event handlers, callbacks, and effects. Binary assets and generated data are named by the job they serve.

### Backend

#### [backend/app.py](../backend/app.py)

- `create_app` builds FastAPI with CORS, app-scoped services, route modules, and frontend serving. The module exports its default instance as `app`.
- `handle_service_error` turns an application error into an HTTP status and a JSON `detail` field.
- `mount_frontend` exposes compiled assets when the build is present. Its `serve_frontend` handler resolves paths inside the distribution directory and falls back to the SPA entry point for browser routes.

#### [backend/services.py](../backend/services.py)

- `ProgressRepository` defines the storage operations the learning service needs. `get_user_progress` reads one user's progress. `record_sign_progress` records an attempt and returns the updated summary.
- `AppServices` holds the predictor, account service, custom-sign service, progress adapter, and landmark extractor for one application.
- `default_services` wires the real SQLite module and a recording store shared by the custom-sign service and predictor.
- `get_services` reads the request's application dependencies. `Services` makes that accessor available to route functions through FastAPI.
- `get_optional_current_user` extracts the Bearer credential and asks the account service for a user or guest profile.

#### [backend/accounts.py](../backend/accounts.py)

- `AccountRepository` describes the account storage interface. `create_user` writes an account. `get_user_by_id` retrieves its profile. `get_user_by_username_or_email` retrieves credentials for registration checks or sign-in.
- `AccountService.__init__` receives the repository.
- `AccountService.register` normalizes inputs, validates them, checks duplicates, and saves the salted password hash.
- `AccountService.login` looks up the identifier and verifies the supplied password.
- `AccountService.optional_user` decodes a token and looks up its user, with a guest profile as the default.
- `AccountService._session` creates the token response and selects the profile fields exposed to the browser.

#### [backend/auth.py](../backend/auth.py)

- `hash_password` derives a PBKDF2-HMAC-SHA256 hash with a supplied or newly generated salt.
- `verify_password` recomputes the hash and compares it in constant time.
- `_b64url_encode` creates unpadded URL-safe Base64. `_b64url_decode` restores padding before decoding.
- `create_access_token` signs a JWT with the user identity and expiry.
- `decode_access_token` verifies the signature and expiry and returns valid claims.

#### [backend/database.py](../backend/database.py)

- `get_db_connection` opens the configured SQLite file with named rows and foreign-key checks.
- `init_db` creates the users, progress, and custom-sign metadata tables on demand.
- `create_user` saves the normalized identity, credentials, and initial activity values.
- `get_user_by_id` reads the public account fields.
- `get_user_by_username_or_email` reads the matching row for authentication.
- `record_sign_progress` inserts or updates the attempt, updates XP when awarded, and returns the user's progress.
- `get_user_progress` builds the progress map and summary counts.

#### [backend/custom_signs.py](../backend/custom_signs.py)

- `RecordingUpload` bundles the sign name, incoming stream, filename, and session.
- `normalize_sign_name` converts a label to its permitted directory name.
- `has_trainable_sign` checks that at least one non-reserved label has an eligible session split.
- `CustomSignService.__init__` sets up the training state for one store and accepts the training function.
- `CustomSignService._public_status` combines the worker status with the artifact currently eligible for recognition.
- `CustomSignService.list_signs` reports clips, session counts, training readiness, and active model metadata.
- `CustomSignService.record` validates the name and session, stages the video and landmarks, and publishes the files under the store lock.
- `CustomSignService._start_training` marks the job as running and starts a background thread. Its `run_job` callback fits the model, checks the revision before publication, and handles queued retraining. The nested `on_progress` writes job updates and interrupts stale work.
- `CustomSignService.delete` removes a sign from the active dataset, invalidates the model, and triggers or queues retraining when appropriate.
- `CustomSignService.train` checks eligibility and starts a job or reports that training is already running.
- `CustomSignService.status` reads the worker and active artifact under the same lock.

#### [backend/learning.py](../backend/learning.py)

- `LearningAttempt` groups the uploaded path, target gloss, recognition mode, and requesting user.
- `score_attempt` obtains a prediction, asks the practice evaluator for feedback, and records eligible progress. Its nested `get_landmarks` caches one extraction for that attempt.

#### [backend/predictor.py](../backend/predictor.py)

- `ModelArtifactError` represents a model that failed validation. `CustomModelUnavailable` represents a missing, stale, or unavailable custom model.
- `Predictor.__init__` stores model locations and initializes the model-loading lock.
- `Predictor.available` checks that a supported model is present.
- `Predictor._active_artifact` chooses the final CNN-LSTM export or its validation preview.
- `Predictor.metadata` reads the active export's metadata or assembles the landmark model's readiness information.
- `Predictor._load` checks the artifact's identity and reloads the export when its metadata changes.
- `Predictor._get_landmark_predictor` initializes the landmark predictor on first use.
- `Predictor._custom_artifact` gets the current custom heads and optionally requires a particular target label.
- `Predictor.predict_custom` turns a video into a custom recognition request with landmark input.
- `Predictor.predict_custom_landmarks` scores available heads and checks the recording revision before returning candidates.
- `Predictor.predict_landmarks` scores ready-to-use landmark features with the standard model.
- `Predictor.predict` runs standard video inference, combines available model results where applicable, and returns the public prediction.

#### [backend/state.py](../backend/state.py), [backend/uploads.py](../backend/uploads.py), and [backend/errors.py](../backend/errors.py)

- `optional_json` reads an optional report or metadata file. `training_state` reads the current worker and experiment files. `public_metrics` assembles the diagnostics response.
- `video_suffix` chooses a supported temporary-file extension. `copy_bounded_video` streams an upload while enforcing the maximum size.
- `ServiceError.__init__` stores a status and user-facing detail for the HTTP error adapter.
- [backend/__init__.py](../backend/__init__.py) and [backend/features/__init__.py](../backend/features/__init__.py) define the backend packages.

#### Feature route files

| File | Functions |
| --- | --- |
| [accounts.py](../backend/features/accounts.py) | `RegisterRequest` and `LoginRequest` describe JSON bodies. `register` creates the account session. `login` starts a session for an existing user. `get_current_user_profile` returns the account or guest profile. |
| [custom_signs.py](../backend/features/custom_signs.py) | `get_custom_signs` lists signs. `record_custom_sign` translates a multipart request into a recording upload. `delete_custom_sign` removes one label. `train_custom` starts training. `get_custom_train_status` returns polling data. |
| [diagnostics.py](../backend/features/diagnostics.py) | `health` summarizes readiness and model revisions. `classes` lists the standard vocabulary and active custom labels. `metrics` returns public reports. `training` returns background experiment status. |
| [learning.py](../backend/features/learning.py) | `get_learning_curriculum` returns standard and eligible custom lessons. `stream_reference_video` resolves and streams a lesson video. `evaluate_learning_attempt` stages the clip and calls the scoring service. `get_user_learning_progress` returns a guest default or saved progress. |
| [recognition.py](../backend/features/recognition.py) | `predict` checks the upload and readiness, delegates to standard or custom inference, maps model errors to HTTP errors, and removes the temporary file. |

### Frontend

#### [frontend/src/App.jsx](../frontend/src/App.jsx)

- `App` owns navigation, session and app-wide API state. Its periodic effect refreshes server data and signed-in progress.
- `fetchUserData` loads the profile and progress, checking the current token before displaying the results.
- `refreshData` loads readiness, metrics, classes, and the curriculum.
- `handleAuthSuccess` installs the new session and opens Signing Studio.
- `handleLogout` clears the stored token and resets profile and progress state.
- `updateCustomModel` updates model availability and revision when custom training state changes.

#### [SigningStudio.jsx](../frontend/src/features/recognition/SigningStudio.jsx)

- `SigningStudio` renders the camera, file input, mode selector, and prediction results. Its effects manage the preview, lighting check, and custom-model selection.
- `checkLighting` samples preview pixels on a small canvas and uses their average luminance to update the lighting indicator.
- `startCamera` requests camera access. `stopCamera` stops its tracks and timers.
- `startRecording` collects a timed MediaRecorder clip. `stopRecording` ends that recording.
- `chooseFile` replaces the selected clip from the file picker.
- `recognize` sends the clip and recognition mode to the API and displays the response or error.

#### [CustomSignsStudio.jsx](../frontend/src/features/custom-signs/CustomSignsStudio.jsx)

- `CustomSignsStudio` combines recording, clip review, sign management, and training status. Its effects connect the viewfinder and poll the backend.
- `loadSigns` refreshes signs, session counts, training information, and app-wide model availability.
- `openCamera` requests the viewfinder stream. `closeCamera` releases the stream and recording timers.
- `startSampleRecording` collects a timed clip for the selected sign.
- `discardAndRetake` clears the preview so another sample can be recorded.
- `saveSampleClip` sends the approved clip with its session ID and refreshes the sign list.
- `deleteSign` confirms removal, calls the delete route, and updates the listing.
- `startTraining` sends the training request and refreshes the job status.
- `startNewSession` creates a new session ID, selects the sign, and focuses the name field.

#### [LearningSpace.jsx](../frontend/src/features/learning/LearningSpace.jsx)

- `LearningSpace` renders the level picker, lesson cards, demonstration video, practice modal, and feedback. It derives the active level and progress totals from the curriculum.
- `stopPracticeCamera` stops tracks and outstanding recording timers.
- `closePracticeModal` closes the current lesson and clears practice state.
- `openPractice` selects the requested lesson and initializes playback settings.
- `startPracticeAttempt` opens the camera and runs the practice countdown.
- `beginRecordClip` records the timed attempt and sends its resulting video to the submit handler.
- `submitAttempt` posts the video and target, supplies the session token, updates feedback and progress, and triggers the success animation.
- `handleNextSign` advances to the next demonstration within the current level.

#### Account, diagnostics, and shared files

| File | Functions and responsibility |
| --- | --- |
| [AuthModal.jsx](../frontend/src/features/accounts/AuthModal.jsx) | `AuthModal` renders the register and login form. `handleSubmit` chooses the endpoint, handles failures, stores the token, and reports success to the shell. |
| [LandingHero.jsx](../frontend/src/features/accounts/LandingHero.jsx) | `LandingHero` shows the signed-out introduction and account or guest entry actions. |
| [Diagnostics.jsx](../frontend/src/features/diagnostics/Diagnostics.jsx) | `Accuracy` shows reported benchmark metrics. `Training` displays offline worker progress. `Vocabulary` filters the published classes. |
| [HowToLearnFlowchart.jsx](../frontend/src/features/learning/HowToLearnFlowchart.jsx) | `HowToLearnFlowchart` renders the lesson practice sequence. |
| [confetti.js](../frontend/src/features/learning/confetti.js) | `triggerConfettiShower` starts the success animation. Its `frame` function emits confetti and schedules the next frame until the end time. |
| [Header.jsx](../frontend/src/shell/Header.jsx) | `Header` chooses signed-out controls or tab navigation, profile statistics, and model status. |
| [api.js](../frontend/src/shared/api.js) | `getJson` makes an uncached GET request and throws for a failed HTTP status. |
| [format.js](../frontend/src/shared/format.js) | `pct` formats a fraction as a percentage. `title` formats hyphenated identifiers for display. |
| [main.jsx](../frontend/src/main.jsx) | Mounts React and loads the stylesheet entry point. |
| [style.css](../frontend/src/style.css) | Imports the style layers in cascade order. [foundation.css](../frontend/src/styles/foundation.css) holds shared tokens, layouts, and components. [responsive.css](../frontend/src/styles/responsive.css) adjusts them at small widths. |
| Feature styles | [accounts/styles.css](../frontend/src/features/accounts/styles.css) styles account and landing views. [custom-signs/styles.css](../frontend/src/features/custom-signs/styles.css) styles the recording and training panel. [learning/styles.css](../frontend/src/features/learning/styles.css) styles lessons and practice feedback. [shell/styles.css](../frontend/src/shell/styles.css) styles tab navigation and profiles. |
| Frontend configuration | [index.html](../frontend/index.html) supplies the React mount point. [vite.config.js](../frontend/vite.config.js) configures JSX and the development proxy. [eslint.config.js](../frontend/eslint.config.js) selects JavaScript and React Hooks checks. [package.json](../frontend/package.json) defines scripts and dependencies, and [package-lock.json](../frontend/package-lock.json) pins dependency resolution. |

### Models and learning data

#### [ml/landmarks.py](../ml/landmarks.py)

- `preprocess_for_mediapipe` sizes a frame, adjusts luminance, and produces RGB input.
- `extract_raw_frame` converts a MediaPipe result to the hand and pose coordinate layout used by the model.
- `normalize_landmarks` centers and scales the sequence using shoulder geometry.
- `temporal_resample` selects the requested number of frames from a landmark sequence.
- `get_shared_holistic` lazily creates and returns the shared tracker and its lock.
- `extract_video_landmark_sequence` decodes frames, applies the frame and size bounds, and normalizes the resulting points.
- `extract_video_landmarks` converts a video directly to a fixed-length tensor.
- `extract_inference_landmarks` selects the decode limits for interactive requests.
- `compute_enhanced_features` builds the expanded kinematic and spatial feature representation. Its `finger_dists` helper computes selected distances within each hand.

#### [ml/landmark_model.py](../ml/landmark_model.py) and [ml/landmark_predict.py](../ml/landmark_predict.py)

- `TemporalAttention.__init__` defines the frame scoring layers. `TemporalAttention.forward` combines sequence features using learned frame weights.
- `ConvTemporalBlock.__init__` configures a temporal convolution and its supporting layers. `ConvTemporalBlock.forward` transforms the frame sequence.
- `LandmarkClassifier.__init__` assembles the input projection, temporal blocks, recurrent layers, attention, and classifier.
- `LandmarkClassifier.encode` turns feature frames into a fixed-width embedding. `LandmarkClassifier.forward` applies the classification head.
- `LandmarkPredictor.__init__` chooses the runtime device and initializes checkpoint metadata. `LandmarkPredictor.is_available` checks for the checkpoint file. `LandmarkPredictor._load` reconstructs the architecture and loads the weights.
- `LandmarkPredictor.embedding` returns the normalized base representation for custom recognition.
- `LandmarkPredictor.predict_landmarks` scores prepared landmark features, ranks the classes, and applies the cutoff.
- `LandmarkPredictor.predict_video` converts a video to model input and handles clips with insufficient detected hand data.

#### [ml/custom_train.py](../ml/custom_train.py)

- `Recording` pairs a clip path with its recording session. `CustomSnapshot` stores the grouped recordings and their fingerprint.
- `scan_custom_dataset` lists clips under each sign and prefers cached landmarks for a clip when available.
- `_checkpoint_hash` caches the hash for a checkpoint file identity.
- `CustomSignStore.__init__` sets paths and the shared lock. `CustomSignStore.base_identity` fingerprints the base checkpoint.
- `CustomSignStore.snapshot` reads session metadata and computes the recording-set revision.
- `CustomSignStore.active` validates a published custom artifact against the current recording set and checkpoint.
- `CustomSignStore.publish` writes an artifact only if the recording and checkpoint identities still match.
- `group_sessions` groups samples by recorded session. `split_sessions` picks an eligible held-out session and returns the remaining training examples.
- `_sequence` loads validated cached point arrays or extracts points from the video.
- `_fit_head` fits one classifier using positives and difficult negatives and keeps it when session validation separates them.
- `_background_embeddings` computes or reuses standard ASL reference embeddings.
- `train_custom_model` builds and validates eligible custom heads against ASL examples and other labels. Publication belongs to the caller.
- `score_custom_heads` ranks heads whose scores meet their validation cutoffs.

#### [ml/curriculum.py](../ml/curriculum.py) and [ml/learn_eval.py](../ml/learn_eval.py)

- `build_curriculum` combines level definitions, guidance, and clip IDs and optionally saves the resulting document.
- `get_curriculum` reads or builds the standard path and appends eligible custom lessons.
- `_custom_videos` finds media files in one custom sign directory.
- `resolve_reference_video` locates bundled, archived, or custom lesson media.
- `analyze_kinematics` measures visibility, active hands, position, and motion from landmark data.
- `evaluate_sign_attempt` compares the prediction with the target and produces a practice result, feedback, and XP.

#### [ml/model.py](../ml/model.py) and [ml/inference/artifacts.py](../ml/inference/artifacts.py)

- `FrameAttention.__init__` creates the attention scoring layer. `FrameAttention.forward` reduces a video sequence using its learned frame weights.
- `CNNLSTM.__init__` assembles the image feature backbone and recurrent sequence classifier.
- `CNNLSTM.train` applies the requested mode while respecting frozen backbone layers.
- `CNNLSTM.encode` computes frame features. `CNNLSTM.classify` converts the feature sequence to logits. `CNNLSTM.forward` runs both steps.
- `choose_device` resolves the requested device and checks automatic MPS support.
- `load_checkpoint` validates checkpoint metadata, creates the matching architecture, and loads the state dictionary.
- `load_artifact` validates the export's files, vocabulary, and calibration before returning the model bundle.
- [ml/inference/__init__.py](../ml/inference/__init__.py) identifies the runtime artifact-loading package.

#### [ml/video.py](../ml/video.py), [ml/io.py](../ml/io.py), and [ml/cache.py](../ml/cache.py)

- `boundaries` interprets annotated frame bounds using the video's FPS and source kind. `info` reads capture properties. `inspect_video` decodes the selected interval and reports its usable bounds.
- `sample_indices` selects ordered frame positions. `letterbox` fits an image to the expected canvas. `read_clip` creates the normalized fixed-length video input for CNN-LSTM.
- `read_json` reads structured data. `write_json` writes it atomically. `fingerprint` hashes a stable JSON representation. `sha256` hashes file contents.
- `require_space` checks available space before large writes. `load_manifest` reads the dataset manifest and validates its structure.
- `FeatureCache.__init__` stores the cache location and byte budget. `FeatureCache.key` identifies features by inputs and preprocessing. `FeatureCache.get` retrieves cached features. `FeatureCache.put` writes features subject to the cache budget.

#### [ml/metrics.py](../ml/metrics.py) and [ml/reporting.py](../ml/reporting.py)

- `probabilities` converts logits to temperature-scaled class probabilities.
- `classification_metrics` computes rank accuracy and class-level metrics.
- `rejection_metrics` reports the effect of a confidence cutoff on coverage, accepted accuracy, and negative clips.
- `choose_threshold` picks a cutoff using validation performance. `selection_key` orders candidate runs by validation metrics.
- `training_plots` saves plots from the recorded training history.

### Dataset and experiment commands

#### [ml/cli.py](../ml/cli.py) and command wrappers

- `main` defines command arguments, imports the implementation for the requested command when needed, and prints its JSON result. It maps supported operational errors to a readable exit message.
- [ml/data.py](../ml/data.py), [ml/train.py](../ml/train.py), [ml/evaluate.py](../ml/evaluate.py), and [ml/experiments.py](../ml/experiments.py) expose compatibility imports for the implementations listed below.
- [ml/jobs.py](../ml/jobs.py) exposes the job functions and forwards `python -m ml.jobs` to the worker. [ml/landmark_train.py](../ml/landmark_train.py) forwards the landmark training entry point.
- [ml/__init__.py](../ml/__init__.py), [ml/datasets/__init__.py](../ml/datasets/__init__.py), and [ml/offline/__init__.py](../ml/offline/__init__.py) define the package boundaries.

#### [ml/datasets/metadata.py](../ml/datasets/metadata.py)

- `fetch_metadata` retrieves the pinned upstream files and records checksums and derived metadata.
- `build_records` validates official IDs, labels, and split membership and builds the local records in stable order.

#### [ml/datasets/acquisition.py](../ml/datasets/acquisition.py)

- `source_kind` identifies original videos that need annotation-based trimming.
- `locate` finds the single known file for a video ID.
- `download_one` acquires a bounded clip, checks its decoding, and promotes it to its final path.
- `acquire` coordinates resumable downloads with a worker pool and host failure limits. Its `run` callback fetches one record and handles per-host bookkeeping.
- `acquire_mirror` fills gaps from a pinned mirror. Its `run` callback handles the mirror file for one ID.
- `acquire_archives` verifies the pinned archive shards and extracts eligible, checksum-checked official clips.

#### [ml/datasets/audit.py](../ml/datasets/audit.py)

- `cross_groups` groups rows that share a value across official dataset partitions.
- `audit` accounts for every official clip, marks duplicates that would leak held-out footage into training, and writes the manifest and audit reports.

#### [ml/offline/training.py](../ml/offline/training.py)

- `seed_everything` sets reproducible RNG state. `rng_state` captures the current generators and `restore_rng` restores them during resume.
- `atomic_checkpoint` saves a checkpoint through a temporary path. `state_hash` fingerprints tensor state for provenance.
- `ClipInputs.__init__` configures frame count, device, and feature caching. `ClipInputs.one` prepares one clip or reuses its cached features. `ClipInputs.batch` assembles several clip inputs. `ClipInputs.forward` calls the appropriate model path for those inputs.
- `usable_rows` selects decoded samples for a split. `evaluate_rows` gathers model logits and target labels.
- `prepare_rows` selects eligible data for a training stage. `validate_config` checks that the stage configuration is supported.
- `train` runs the configured experiment, validates initialization and resume provenance, and records checkpoints and metrics.
- `extract_features` builds frozen features from the approved training and validation inputs.

#### [ml/offline/evaluation.py](../ml/offline/evaluation.py)

- `collect` checks checkpoint and manifest compatibility before evaluating one split. `evaluate` reports validation results.
- `fit_temperature` fits score scaling to validation logits. Its `closure` supplies the optimizer's loss and gradient.
- `calibrate` fits temperature and rejection settings and records their checkpoint provenance.
- `predict` runs one video through a validated exported CNN-LSTM model. `benchmark` measures repeated decode and inference times.
- `webcam_audit` validates a CSV of labeled recordings and writes a manifest.
- `validate_webcam` reads the manifest. `validate_webcam_value` checks data membership, signers, and fingerprints.
- `webcam_logits` computes logits for the webcam clips. `evaluate_webcam` reports model performance for the held-out webcam scope.

#### [ml/offline/release.py](../ml/offline/release.py), [ml/offline/experiments.py](../ml/offline/experiments.py), and [ml/offline/jobs.py](../ml/offline/jobs.py)

- `freeze_release` records the three-seed release and the model chosen on validation data. `test_release` evaluates the frozen release on the official test split.
- `_write_artifact` packages model state, labels, calibration, and integrity checks. `export_model` exports the selected frozen checkpoint. `export_preview` packages a validation-only checkpoint with preview metadata.
- `run_experiments` coordinates sanity, training, selection, release, and optional webcam evaluation. Its `run` helper prepares or resumes one experiment. Its `score` helper supplies the validation ranking.
- `start_training` launches a background worker with a log. `status` reads persisted job state and checks whether the process is alive. `worker` holds the exclusive experiment lock and persists the final outcome.

#### [ml/offline/landmark_training.py](../ml/offline/landmark_training.py)

- `seed_everything` seeds the landmark experiment's generators.
- `FocalLoss.__init__` sets loss parameters. `FocalLoss.forward` computes the weighted classification loss.
- `LandmarkDataset.__init__` loads dataset settings and selects a split. `LandmarkDataset.__len__` returns split size. `LandmarkDataset._augment` transforms training coordinates. `LandmarkDataset.__getitem__` loads a sample and returns its enhanced features and target.
- `train_epoch` updates weights over one pass through the training loader. `evaluate` computes loss, accuracy, and prediction arrays.
- `train_landmark_model` fits and evaluates the landmark classifier and writes its checkpoint and report.

### Quality, scripts, and deployment files

| File | Role and functions |
| --- | --- |
| [README.md](../README.md) | Setup, architecture map, quality commands, deployment, and offline experiment procedures. |
| [commands.md](../commands.md) | Short commands for starting the API and Vite. |
| [.python-version](../.python-version) | Selects the project's Python version. |
| [pyproject.toml](../pyproject.toml) | Defines Python dependencies, packaging, the `asl` entry point, pytest settings, and Ruff rules. |
| [requirements.lock](../requirements.lock) | Pins the Python packages used by the application build. |
| [requirements-quality.txt](../requirements-quality.txt) | Pins the pre-commit runner used by local development and CI. |
| [.pre-commit-config.yaml](../.pre-commit-config.yaml) | Runs pinned Ruff and the frontend lint and format checks. |
| [.gitignore](../.gitignore) | Excludes local environments, credentials, caches, recordings, and generated state from Git. |
| [.dockerignore](../.dockerignore) | Excludes local and generated files from the Docker build context. |
| [Dockerfile](../Dockerfile) | Builds the frontend and defines the Python base, test, and production images. |
| [docker-compose.yml](../docker-compose.yml) | Defines the containerized app for local Compose use. |
| [.github/workflows/deploy.yml](../.github/workflows/deploy.yml) | Gates build and smoke checks on linting, then publishes and deploys eligible `main` builds. |
| [deploy/ci-aws.yml](../deploy/ci-aws.yml) | Declares the ECR repository and IAM resources for GitHub OIDC and EC2. |
| [deploy/Caddyfile](../deploy/Caddyfile) | Terminates HTTPS and forwards requests to the app. |
| [scripts/deploy_aws.sh](../scripts/deploy_aws.sh) | Serializes deployments, pulls the requested image digest, mounts state, and checks the new app. `cleanup` removes temporary files and restores the previous container when a switch fails. |
| [scripts/start-public-tunnel.sh](../scripts/start-public-tunnel.sh) | Chooses a supported local tunnel CLI and starts a temporary HTTPS tunnel. |
| [scripts/extract_all_landmarks.py](../scripts/extract_all_landmarks.py) | `init_worker` prepares each worker. `process_sample` extracts and saves landmarks for one clip. `main` schedules the extraction and reports its results. |
| [scripts/eval_confusion.py](../scripts/eval_confusion.py) | `main` parses the requested split and model, runs evaluation, and writes the confusion matrix, class metrics, and biggest errors. |

#### Document generators

The PDF generators assemble ReportLab documents. In each generator, `_register_fonts` registers the bundled or available fonts, `_styles` builds paragraph styles, `_header_footer` draws page furniture, `_table` creates a styled table, and `_bullets` lays out a list. Each `build` function composes and saves that generator's PDF.

- [generate_architecture_pdf.py](../scripts/generate_architecture_pdf.py) creates [Architecture-Design.pdf](Architecture-Design.pdf). `_box_label` draws diagram labels. `_SystemDiagram.__init__` sizes the system drawing and `_SystemDiagram.draw` renders its components and connections. `_ERDiagram.__init__` sets up the database drawing, `_ERDiagram._box` draws an entity, and `_ERDiagram.draw` composes the relationships.
- [generate_month1_script_pdf.py](../scripts/generate_month1_script_pdf.py) creates [Month1-Viva-Script.pdf](Month1-Viva-Script.pdf). `_script_block` formats one segment of the spoken walkthrough.
- [generate_ojt_prd_pdf.py](../scripts/generate_ojt_prd_pdf.py) generates the requirements document. `_ArchDiagram.__init__` initializes its drawing and `_ArchDiagram.draw` renders the proposed architecture. [OJT-PRD.pdf](OJT-PRD.pdf) and [PRD_Sign_Language_Gesture_Recognizer.pdf](PRD_Sign_Language_Gesture_Recognizer.pdf) preserve requirements material, with [OJT-PRD-Template.pdf](OJT-PRD-Template.pdf) as the source template.
- [orange-bar-sample.png](assets/orange-bar-sample.png) and [polaris-logo.png](assets/polaris-logo.png) are reference graphics for the PDF layouts.

### Behavior tests

#### [tests/conftest.py](../tests/conftest.py) and [tests/test_api.py](../tests/test_api.py)

- `clip` builds a small video fixture for decode tests.
- `test_public_status_and_vocabulary_are_available` checks readiness, class counts, and public metrics.
- `test_prediction_returns_503_before_model_export` checks the unavailable-model response.
- `test_prediction_validates_media_type` checks the unsupported-upload response.
- `test_uploaded_video_is_removed_after_prediction` checks staging and cleanup. Its `fake_predict` inspects the temporary file and returns a fixed result.
- `test_incompatible_model_artifact_returns_503` checks the model-error response.

#### [tests/test_custom.py](../tests/test_custom.py)

- `store` constructs a temporary recording store. `client` wires it into an isolated API, using `Encoder.embedding` and `Encoder.predict_video` to provide deterministic model results.
- `_recordings` writes session fixtures. `_artifact` constructs a revision-bound model fixture. `_wait_for_training` polls until the background job has settled.
- `test_custom_signs_listing_and_status` checks the empty studio. `test_custom_sign_empty_record_validation` checks name validation.
- `test_training_requires_recordings_in_separate_sessions` checks the training eligibility rule. `test_recording_endpoint_preserves_session_boundaries` checks that uploads retain their session and that reserved names are rejected.
- `test_stale_legacy_model_does_not_take_over_asl` checks standard recognition with old model files present.
- `test_custom_recognition_is_explicit_and_deletion_survives_restart` checks explicit custom mode, deletion, and stale artifact invalidation.
- `test_deleting_during_training_rebuilds_only_remaining_signs` checks queued retraining. Its `train` fixture pauses and resumes each job to exercise ordering.
- `test_prediction_in_progress_rechecks_deletion` checks inference during deletion. Its `embedding` callback blocks long enough to delete the sign before a response is available.
- `test_custom_head_accepts_held_out_sign_and_rejects_negative` tests the classifier's validation and scoring with simple known vectors.

#### [tests/test_learn.py](../tests/test_learn.py)

- `test_auth_password_hashing` verifies hashes and salts. `test_jwt_token_creation_and_verification` exercises valid and invalid tokens. `test_auth_api_flow` covers registration, login, and profile retrieval.
- `test_curriculum_integrity` checks level and word coverage. `test_reference_video_resolver` checks the media path and response. `test_bundled_lesson_videos_match_curriculum_and_wlasl` verifies the saved and regenerated curriculum against official records.
- `test_learning_progress_recording` checks SQLite progress updates. `test_evaluate_sign_attempt_feedback` checks corrective feedback for a mismatched sign.
- `test_evaluation_reuses_extraction_and_counts_the_detected_hand` tests extraction reuse and hand counting. Its nested `extract` checks the staged file, and `predict` supplies a model result using those landmarks.
- `test_landmark_prediction_rejects_video_without_hands` checks the hands-absent prediction result.

#### [tests/test_data.py](../tests/test_data.py)

- `example` builds minimal official metadata and split fixtures.
- `test_official_mapping_does_not_follow_filenames_or_metadata_order` checks stable vocabulary mapping. `test_mapping_rejects_conflicts_and_split_changes` verifies dataset validation. `test_original_and_pretrimmed_detection` checks source classification.
- `test_signer_zero_is_valid_and_cross_split_duplicates_are_reported` checks grouping. `test_audit_accounts_for_missing_corrupt_and_usable` verifies per-sample reporting. `test_duplicate_training_copy_is_explicitly_excluded_without_moving_splits` covers duplicate leakage prevention.
- `test_disk_floor_prevents_writes` checks the space guard. `test_download_resume_skips_existing_file` checks resume behavior.
- `test_archive_import_validates_mapping_checksum_and_preserves_existing` tests archive provenance and local file preservation. Its `response` fixture simulates the archive server.

#### [tests/test_jobs.py](../tests/test_jobs.py), [tests/test_metrics.py](../tests/test_metrics.py), and [tests/test_release.py](../tests/test_release.py)

- `test_status_does_not_report_dead_worker_as_running` checks process liveness. `test_background_launch_uses_argument_vector_and_records_log_path` checks the worker launch contract.
- `test_known_confusion_and_missing_class_denominator` checks class metrics, including absent classes. `test_coverage_and_negative_false_acceptance_are_separate` verifies rejection coverage and false accepts.
- `test_threshold_objective_and_fallback` tests the cutoff selection logic. `test_temperature_preserves_ranking` checks that temperature scaling preserves class order.
- `fixtures` creates checkpoints and calibration data. `test_release_selects_only_validation_and_is_immutable` verifies release selection and freezing. `test_duplicate_seed_and_mismatched_calibration_rejected` checks provenance safeguards.
- `test_corrupted_prediction_artifact_is_rejected_before_loading` verifies file-integrity checking. `test_real_model_export_predict_and_rejection_contract` exports and uses a real model and checks the response.

#### [tests/test_resume_integration.py](../tests/test_resume_integration.py), [tests/test_training.py](../tests/test_training.py), and [tests/test_video.py](../tests/test_video.py)

- `TinyCNNLSTM.__init__` constructs a small test model. `TinyCNNLSTM.classify` scores its inputs. `TinyInputs.__init__`, `TinyInputs.batch`, and `TinyInputs.forward` supply deterministic inputs for that test.
- `test_interrupted_resume_matches_uninterrupted_training` compares the completed and resumed checkpoints. Its `interrupt_on_second_epoch` simulates a stop after a saved checkpoint.
- `test_frozen_and_finetuned_gradients_and_bn_statistics` checks the CNN backbone's training modes. `test_rng_and_checkpoint_resume` checks RNG restoration. `test_feature_cache_provenance_and_budget` checks feature cache keys and storage limits.
- `test_missing_training_class_blocks_full_run` checks the data coverage gate. `test_temperature_fit_does_not_increase_validation_loss` checks calibration loss. `test_webcam_signers_cannot_leak_between_roles` checks signer separation.
- `test_cpu_device_probe` covers explicit CPU selection. `test_mps_cpu_prediction_parity` compares devices when MPS is available.
- `test_fps_scaled_boundaries_and_no_double_trim` checks frame boundaries. `test_short_sampling_repeats_and_preserves_order` covers short sequences. `test_rgb_normalization_temporal_order_and_determinism` checks preprocessing.
- `test_inspection_decodes_interval_and_rejects_invalid` tests the clip decoder. `test_container_rounding_is_corrected_but_large_truncation_rejected` checks truncated clips. Its `MiscountedCapture.__init__` wraps a video capture, `MiscountedCapture.get` supplies an inaccurate frame count, and `MiscountedCapture.__getattr__` delegates other operations.

### Checked-in data, models, and reports

| File | Role |
| --- | --- |
| [artifacts/landmarks/best_landmark_model.pt](../artifacts/landmarks/best_landmark_model.pt) | Base landmark weights and vocabulary shipped in the production image. |
| [artifacts/landmarks/report.json](../artifacts/landmarks/report.json) | Stored validation and test metrics for diagnostics. |
| [artifacts/landmarks/custom_model.pt](../artifacts/landmarks/custom_model.pt) and [custom_manifest.json](../artifacts/landmarks/custom_manifest.json) | Legacy custom model files from the earlier combined-model implementation. Current Custom Signs uses revision-bound `custom_heads.json` in application state. |
| [configs/sanity.json](../configs/sanity.json) | Five-class experiment configuration used to check that the training pipeline can learn. |
| [configs/baseline.json](../configs/baseline.json) | Frozen-backbone CNN-LSTM training configuration. |
| [configs/finetune.json](../configs/finetune.json) | Fine-tuning configuration used after baseline initialization. |
| [archive_log.json](../data/wlasl100/archive_log.json) | Per-clip archive outcomes and provenance. |
| [C-UDA-1.0.pdf](../data/wlasl100/metadata/C-UDA-1.0.pdf) | Terms accompanying the WLASL data. |
| [WLASL_v0.3.json](../data/wlasl100/metadata/WLASL_v0.3.json) | Upstream gloss, clip, and signer annotations. |
| [archive_folder_labels.txt](../data/wlasl100/metadata/archive_folder_labels.txt) | Mapping from archive directory positions to glosses. |
| [archive_provenance.json](../data/wlasl100/metadata/archive_provenance.json) | Archive shard revision and integrity records. |
| [curriculum.json](../data/wlasl100/metadata/curriculum.json) | Saved levels, guidance, demonstration IDs, and lesson URLs. |
| [label_map.json](../data/wlasl100/metadata/label_map.json) | Ordered standard class vocabulary. |
| [lesson_videos.json](../data/wlasl100/metadata/lesson_videos.json) | Selected WLASL demonstration ID per standard gloss. |
| [nslt_100.json](../data/wlasl100/metadata/nslt_100.json) | Official WLASL-100 class and split assignments. |
| [provenance.json](../data/wlasl100/metadata/provenance.json) | Pinned metadata revision and source file checksums. |
| [records.json](../data/wlasl100/metadata/records.json) | Derived index connecting official IDs to glosses, split membership, signers, sources, and annotations. |
| [reports/learn_asl_audit.csv](../reports/learn_asl_audit.csv) | Per-sign lesson audit and source comparisons. |
| [reports/implementation_status.md](../reports/implementation_status.md) | Historical progress notes from the project implementation. |
| [Confusion report](../reports/confusion) | [matrix.tsv](../reports/confusion/matrix.tsv) records class-to-class counts, [per_class.json](../reports/confusion/per_class.json) records class metrics, and [top_errors.txt](../reports/confusion/top_errors.txt) lists frequent confusions. |
| [Test split confusion report](../reports/confusion_test) | [matrix.tsv](../reports/confusion_test/matrix.tsv), [per_class.json](../reports/confusion_test/per_class.json), and [top_errors.txt](../reports/confusion_test/top_errors.txt) contain those results for the official test split. |
| [Validation split confusion report](../reports/confusion_val) | [matrix.tsv](../reports/confusion_val/matrix.tsv), [per_class.json](../reports/confusion_val/per_class.json), and [top_errors.txt](../reports/confusion_val/top_errors.txt) contain those results for the validation split. |

#### Bundled demonstration files

Each MP4 supplies the reference motion for its named gloss. The lesson API serves the file when a learner opens that sign.

- **Level 1 — Daily Essentials & Questions** [yes.mp4](../data/wlasl100/web_reference_videos/yes.mp4), [no.mp4](../data/wlasl100/web_reference_videos/no.mp4), [help.mp4](../data/wlasl100/web_reference_videos/help.mp4), [fine.mp4](../data/wlasl100/web_reference_videos/fine.mp4), [who.mp4](../data/wlasl100/web_reference_videos/who.mp4), [what.mp4](../data/wlasl100/web_reference_videos/what.mp4), [how.mp4](../data/wlasl100/web_reference_videos/how.mp4), [now.mp4](../data/wlasl100/web_reference_videos/now.mp4), [later.mp4](../data/wlasl100/web_reference_videos/later.mp4), [before.mp4](../data/wlasl100/web_reference_videos/before.mp4), [last.mp4](../data/wlasl100/web_reference_videos/last.mp4), [year.mp4](../data/wlasl100/web_reference_videos/year.mp4), [time.mp4](../data/wlasl100/web_reference_videos/time.mp4), [right.mp4](../data/wlasl100/web_reference_videos/right.mp4), [wrong.mp4](../data/wlasl100/web_reference_videos/wrong.mp4), [same.mp4](../data/wlasl100/web_reference_videos/same.mp4), [but.mp4](../data/wlasl100/web_reference_videos/but.mp4)
- **Level 2 — Food & Drinks** [drink.mp4](../data/wlasl100/web_reference_videos/drink.mp4), [eat.mp4](../data/wlasl100/web_reference_videos/eat.mp4), [apple.mp4](../data/wlasl100/web_reference_videos/apple.mp4), [candy.mp4](../data/wlasl100/web_reference_videos/candy.mp4), [corn.mp4](../data/wlasl100/web_reference_videos/corn.mp4), [fish.mp4](../data/wlasl100/web_reference_videos/fish.mp4), [orange.mp4](../data/wlasl100/web_reference_videos/orange.mp4), [pizza.mp4](../data/wlasl100/web_reference_videos/pizza.mp4), [cook.mp4](../data/wlasl100/web_reference_videos/cook.mp4), [full.mp4](../data/wlasl100/web_reference_videos/full.mp4)
- **Level 3 — People, Family & Animals** [family.mp4](../data/wlasl100/web_reference_videos/family.mp4), [mother.mp4](../data/wlasl100/web_reference_videos/mother.mp4), [man.mp4](../data/wlasl100/web_reference_videos/man.mp4), [woman.mp4](../data/wlasl100/web_reference_videos/woman.mp4), [son.mp4](../data/wlasl100/web_reference_videos/son.mp4), [cousin.mp4](../data/wlasl100/web_reference_videos/cousin.mp4), [doctor.mp4](../data/wlasl100/web_reference_videos/doctor.mp4), [secretary.mp4](../data/wlasl100/web_reference_videos/secretary.mp4), [deaf.mp4](../data/wlasl100/web_reference_videos/deaf.mp4), [hearing.mp4](../data/wlasl100/web_reference_videos/hearing.mp4), [meet.mp4](../data/wlasl100/web_reference_videos/meet.mp4), [kiss.mp4](../data/wlasl100/web_reference_videos/kiss.mp4), [dog.mp4](../data/wlasl100/web_reference_videos/dog.mp4), [cow.mp4](../data/wlasl100/web_reference_videos/cow.mp4), [bird.mp4](../data/wlasl100/web_reference_videos/bird.mp4)
- **Level 4 — Everyday Objects & Places** [book.mp4](../data/wlasl100/web_reference_videos/book.mp4), [chair.mp4](../data/wlasl100/web_reference_videos/chair.mp4), [table.mp4](../data/wlasl100/web_reference_videos/table.mp4), [bed.mp4](../data/wlasl100/web_reference_videos/bed.mp4), [clothes.mp4](../data/wlasl100/web_reference_videos/clothes.mp4), [shirt.mp4](../data/wlasl100/web_reference_videos/shirt.mp4), [jacket.mp4](../data/wlasl100/web_reference_videos/jacket.mp4), [hat.mp4](../data/wlasl100/web_reference_videos/hat.mp4), [computer.mp4](../data/wlasl100/web_reference_videos/computer.mp4), [letter.mp4](../data/wlasl100/web_reference_videos/letter.mp4), [paper.mp4](../data/wlasl100/web_reference_videos/paper.mp4), [medicine.mp4](../data/wlasl100/web_reference_videos/medicine.mp4), [city.mp4](../data/wlasl100/web_reference_videos/city.mp4), [school.mp4](../data/wlasl100/web_reference_videos/school.mp4), [africa.mp4](../data/wlasl100/web_reference_videos/africa.mp4), [thursday.mp4](../data/wlasl100/web_reference_videos/thursday.mp4), [birthday.mp4](../data/wlasl100/web_reference_videos/birthday.mp4), [thanksgiving.mp4](../data/wlasl100/web_reference_videos/thanksgiving.mp4), [graduate.mp4](../data/wlasl100/web_reference_videos/graduate.mp4)
- **Level 5 — Colors & Descriptions** [black.mp4](../data/wlasl100/web_reference_videos/black.mp4), [blue.mp4](../data/wlasl100/web_reference_videos/blue.mp4), [brown.mp4](../data/wlasl100/web_reference_videos/brown.mp4), [color.mp4](../data/wlasl100/web_reference_videos/color.mp4), [dark.mp4](../data/wlasl100/web_reference_videos/dark.mp4), [pink.mp4](../data/wlasl100/web_reference_videos/pink.mp4), [purple.mp4](../data/wlasl100/web_reference_videos/purple.mp4), [white.mp4](../data/wlasl100/web_reference_videos/white.mp4), [cool.mp4](../data/wlasl100/web_reference_videos/cool.mp4), [hot.mp4](../data/wlasl100/web_reference_videos/hot.mp4), [thin.mp4](../data/wlasl100/web_reference_videos/thin.mp4), [tall.mp4](../data/wlasl100/web_reference_videos/tall.mp4), [short.mp4](../data/wlasl100/web_reference_videos/short.mp4), [many.mp4](../data/wlasl100/web_reference_videos/many.mp4), [all.mp4](../data/wlasl100/web_reference_videos/all.mp4)
- **Level 6 — Actions, Verbs & Dynamic Signs** [go.mp4](../data/wlasl100/web_reference_videos/go.mp4), [walk.mp4](../data/wlasl100/web_reference_videos/walk.mp4), [dance.mp4](../data/wlasl100/web_reference_videos/dance.mp4), [play.mp4](../data/wlasl100/web_reference_videos/play.mp4), [study.mp4](../data/wlasl100/web_reference_videos/study.mp4), [work.mp4](../data/wlasl100/web_reference_videos/work.mp4), [want.mp4](../data/wlasl100/web_reference_videos/want.mp4), [give.mp4](../data/wlasl100/web_reference_videos/give.mp4), [tell.mp4](../data/wlasl100/web_reference_videos/tell.mp4), [pull.mp4](../data/wlasl100/web_reference_videos/pull.mp4), [change.mp4](../data/wlasl100/web_reference_videos/change.mp4), [finish.mp4](../data/wlasl100/web_reference_videos/finish.mp4), [forget.mp4](../data/wlasl100/web_reference_videos/forget.mp4), [enjoy.mp4](../data/wlasl100/web_reference_videos/enjoy.mp4), [like.mp4](../data/wlasl100/web_reference_videos/like.mp4), [can.mp4](../data/wlasl100/web_reference_videos/can.mp4), [decide.mp4](../data/wlasl100/web_reference_videos/decide.mp4), [need.mp4](../data/wlasl100/web_reference_videos/need.mp4), [paint.mp4](../data/wlasl100/web_reference_videos/paint.mp4), [cheat.mp4](../data/wlasl100/web_reference_videos/cheat.mp4), [basketball.mp4](../data/wlasl100/web_reference_videos/basketball.mp4), [bowling.mp4](../data/wlasl100/web_reference_videos/bowling.mp4), [accident.mp4](../data/wlasl100/web_reference_videos/accident.mp4), [language.mp4](../data/wlasl100/web_reference_videos/language.mp4)

[docs/codebase-guide.md](codebase-guide.md) connects the runtime workflows to this file and function reference.
