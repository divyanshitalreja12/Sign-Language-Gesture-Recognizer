import { useCallback, useEffect, useRef, useState } from "react";
import { getJson } from "../../shared/api";

const TRAINING_POLL_MS = 1000;
const SAMPLE_DURATION_SECONDS = 3.5;
const SAMPLE_DURATION_MS = SAMPLE_DURATION_SECONDS * 1000;

function CustomSignsStudio({ onSignsUpdated, onOpenSigningStudio }) {
  const [signs, setSigns] = useState([]);
  const [samplesPerSession, setSamplesPerSession] = useState(2);
  const [signName, setSignName] = useState("");
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const lastTrainingUpdate = useRef(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(
    SAMPLE_DURATION_SECONDS,
  );
  const [previewBlob, setPreviewBlob] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [savingSample, setSavingSample] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [trainingState, setTrainingState] = useState({
    status: "idle",
    phase: "idle",
    message: "",
  });
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [trainingError, setTrainingError] = useState("");

  const signNameRef = useRef(null);
  const viewfinderVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const recordIntervalRef = useRef(null);
  const recordTimeoutRef = useRef(null);

  const loadSigns = useCallback(async () => {
    try {
      const data = await getJson("/api/v1/custom/signs");
      setSigns(data.signs || []);
      if (data.samples_per_session)
        setSamplesPerSession(data.samples_per_session);
      if (data.training_state) setTrainingState(data.training_state);
      onSignsUpdated(data.model_trained, data.manifest?.revision ?? null);
    } catch (e) {
      console.warn("Could not load custom signs:", e);
    }
  }, [onSignsUpdated]);

  useEffect(() => {
    loadSigns();
    const interval = setInterval(async () => {
      try {
        const st = await getJson("/api/v1/custom/status");
        setTrainingState(st);
        if (st.status !== "running") {
          setTrainingBusy(false);
          if (st.updated_at !== lastTrainingUpdate.current) {
            lastTrainingUpdate.current = st.updated_at;
            loadSigns();
          }
        }
      } catch {
        // Keep the last known training status until the next poll.
      }
    }, TRAINING_POLL_MS);
    return () => clearInterval(interval);
  }, [loadSigns]);

  // Viewfinder camera lifecycle
  useEffect(() => {
    if (!cameraActive || !viewfinderVideoRef.current || !streamRef.current)
      return;
    viewfinderVideoRef.current.srcObject = streamRef.current;
    viewfinderVideoRef.current.play().catch((err) => {
      console.warn("Viewfinder play error:", err);
    });
  }, [cameraActive, previewUrl]);

  const openCamera = async () => {
    setStatusMessage("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: "user",
        },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        setPreviewUrl("");
        setPreviewBlob(null);
      }
    } catch (err) {
      setStatusMessage(`Camera access denied or unavailable: ${err.message}`);
      setCameraActive(false);
    }
  };

  const closeCamera = () => {
    clearInterval(recordIntervalRef.current);
    clearTimeout(recordTimeoutRef.current);
    if (recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (viewfinderVideoRef.current) viewfinderVideoRef.current.srcObject = null;
    setCameraActive(false);
    setIsRecording(false);
  };

  useEffect(
    () => () => {
      closeCamera();
    },
    [],
  );

  const cleanName = signName.trim().toLowerCase().replace(/\s+/g, "_");

  const startSampleRecording = () => {
    if (!cleanName) {
      setStatusMessage(
        "Please enter a name for the sign above first (e.g. 'hello', 'coffee').",
      );
      return;
    }
    if (!streamRef.current) {
      openCamera().then(() => {
        setStatusMessage("Camera ready. Click 'Record 3.5s Sample' to begin.");
      });
      return;
    }

    setStatusMessage("");
    chunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    const recorder = new MediaRecorder(streamRef.current, { mimeType });
    recorderRef.current = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data.size) chunksRef.current.push(e.data);
    };

    recorder.onstop = () => {
      clearInterval(recordIntervalRef.current);
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      setPreviewBlob(blob);
      setPreviewUrl(url);
      setIsRecording(false);
      setStatusMessage(
        "Clip recorded! Review the playback above. Keep it or retake?",
      );
    };

    recorder.start();
    setIsRecording(true);
    setRecordingSeconds(SAMPLE_DURATION_SECONDS);

    const startTime = Date.now();
    recordIntervalRef.current = setInterval(() => {
      const elapsed = (Date.now() - startTime) / 1000;
      const remaining = Math.max(0, SAMPLE_DURATION_SECONDS - elapsed);
      setRecordingSeconds(Number(remaining.toFixed(1)));
    }, 100);

    recordTimeoutRef.current = setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, SAMPLE_DURATION_MS);
  };

  const discardAndRetake = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl("");
    setPreviewBlob(null);
    setStatusMessage("Clip discarded. Perform the sign again when ready.");
    if (!streamRef.current) {
      openCamera();
    }
  };

  const saveSampleClip = async () => {
    if (!previewBlob || !cleanName) return;
    setSavingSample(true);
    setStatusMessage(
      `Extracting landmarks and saving clip for '${cleanName}'...`,
    );
    const form = new FormData();
    form.append("sign_name", cleanName);
    form.append("session_id", sessionId);
    form.append("video", previewBlob, `${cleanName}.webm`);

    try {
      const res = await fetch("/api/v1/custom/record", {
        method: "POST",
        body: form,
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Upload failed");
      setStatusMessage(
        `✓ Successfully added sample! Total clips for '${cleanName}': ${json.total_samples}. Record more or retake.`,
      );
      loadSigns();
      // Reset preview and return to camera for next take
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl("");
      setPreviewBlob(null);
    } catch (err) {
      setStatusMessage(`Failed to save sample: ${err.message}`);
    } finally {
      setSavingSample(false);
    }
  };

  const deleteSign = async (targetSign) => {
    if (
      !window.confirm(
        `Delete custom sign '${targetSign}' and all its recorded clips?`,
      )
    )
      return;
    try {
      const response = await fetch(
        `/api/v1/custom/signs/${encodeURIComponent(targetSign)}`,
        { method: "DELETE" },
      );
      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.detail || "Delete failed");
      }
      setStatusMessage(`✓ Deleted '${targetSign}'.`);
      await loadSigns();
    } catch (e) {
      alert("Failed to delete: " + e.message);
    }
  };

  const startTraining = async () => {
    setTrainingBusy(true);
    setTrainingError("");
    try {
      const res = await fetch("/api/v1/custom/train", { method: "POST" });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Training failed to start");
      await loadSigns();
    } catch (err) {
      setTrainingError(err.message);
    } finally {
      setTrainingBusy(false);
    }
  };

  const recordingPending = isRecording || savingSample || Boolean(previewBlob);
  const currentSign = signs.find((s) => s.name === cleanName);
  const currentSessionClips = currentSign?.session_samples?.[sessionId] || 0;
  const startNewSession = (name = cleanName) => {
    setSignName(name);
    setSessionId(crypto.randomUUID());
    setStatusMessage(
      "New recording session started. Change your position or lighting, then record your sign.",
    );
    signNameRef.current?.focus();
  };
  const totalCustomClips = signs.reduce((sum, s) => sum + s.sample_count, 0);
  const readyCount = signs.filter((sign) => sign.training_ready).length;
  const trainingRunning = trainingState.status === "running";

  return (
    <section className="custom-section" id="custom">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">02</span>
          <h2>Custom Sign Path</h2>
        </div>
        <p>
          Record examples of your signs and train them for Custom signs mode in
          Signing Studio.
        </p>
      </div>

      <div className="custom-grid">
        <div className="custom-panel">
          <h3>Record & Review Sample Clips</h3>
          <p>
            Save at least two clips per sign in each of two sessions. Change
            your position or lighting before starting the second session.
          </p>

          <div className="custom-form">
            <div className="custom-input-group">
              <label htmlFor="custom-sign-name">Sign name</label>
              <input
                type="text"
                id="custom-sign-name"
                ref={signNameRef}
                placeholder="e.g. my_sign"
                value={signName}
                onChange={(e) => setSignName(e.target.value)}
                disabled={recordingPending}
              />
              {cleanName && (
                <small style={{ color: "#66726b", fontSize: 12 }}>
                  <strong>
                    {currentSessionClips} / {samplesPerSession}
                  </strong>{" "}
                  clips in this session
                  {currentSign &&
                    ` · ${currentSign.sample_count} saved in total`}
                </small>
              )}
            </div>

            <button
              type="button"
              className="session-btn"
              disabled={recordingPending}
              onClick={() => startNewSession()}
            >
              Start new recording session
            </button>

            {/* Viewfinder / Recording Stage */}
            <div className="custom-stage">
              {previewUrl ? (
                <>
                  <div className="custom-review-notice">
                    <span>
                      🎬 Review Mode · Check if your sign is clear and in-frame
                    </span>
                  </div>
                  <video src={previewUrl} controls autoPlay loop playsInline />
                </>
              ) : cameraActive ? (
                <>
                  <video
                    ref={viewfinderVideoRef}
                    autoPlay
                    muted
                    playsInline
                    className="mirrored"
                  />
                  {isRecording && (
                    <div className="recording-flag">
                      <span /> Recording "{cleanName}" · {recordingSeconds}s
                      remaining
                    </div>
                  )}
                </>
              ) : (
                <div className="custom-stage-empty">
                  <span className="hand-symbol" style={{ fontSize: 42 }}>
                    📷
                  </span>
                  <strong
                    style={{ font: "400 20px 'Libre Caslon Display', serif" }}
                  >
                    Camera Viewfinder
                  </strong>
                  <small style={{ color: "#a5b4ad" }}>
                    Open camera to see your position and signing space before
                    recording
                  </small>
                </div>
              )}
            </div>

            {/* Controls depending on State */}
            {previewUrl ? (
              <div className="review-actions">
                <button
                  className="btn-save-sample"
                  onClick={saveSampleClip}
                  disabled={savingSample}
                >
                  {savingSample
                    ? "Extracting Landmarks & Saving…"
                    : "✓ Keep & Save This Sample"}
                </button>
                <button
                  className="btn-discard-sample"
                  onClick={discardAndRetake}
                  disabled={savingSample}
                >
                  ✕ Discard & Retake
                </button>
              </div>
            ) : (
              <div className="custom-rec-actions">
                {!cameraActive ? (
                  <button className="primary-control" onClick={openCamera}>
                    Open Camera Viewfinder
                  </button>
                ) : (
                  <>
                    <button
                      className="primary-control"
                      style={{
                        background: isRecording ? "#a23e2a" : "var(--green)",
                      }}
                      onClick={startSampleRecording}
                      disabled={isRecording}
                    >
                      {isRecording
                        ? `Recording (${recordingSeconds}s)…`
                        : "Record 3.5s Sample"}
                    </button>
                    <button
                      className="text-control"
                      onClick={closeCamera}
                      disabled={isRecording}
                    >
                      Close Camera
                    </button>
                  </>
                )}
              </div>
            )}
          </div>

          {statusMessage && (
            <p
              style={{
                color: statusMessage.startsWith("✓")
                  ? "var(--green)"
                  : "#505f56",
                fontWeight: 500,
                fontSize: 13,
                background: "#f0ede4",
                padding: "10px 14px",
                borderRadius: 3,
              }}
            >
              {statusMessage}
            </p>
          )}

          <h4
            style={{
              margin: "22px 0 10px",
              fontSize: 12,
              textTransform: "uppercase",
              letterSpacing: ".08em",
              color: "#68716c",
            }}
          >
            Registered Custom Signs ({signs.length} signs · {totalCustomClips}{" "}
            total clips)
          </h4>
          <div className="custom-signs-list">
            {signs.length === 0 ? (
              <p
                style={{ color: "#8a948e", fontStyle: "italic", fontSize: 13 }}
              >
                No custom signs registered yet. Type a name and record above!
              </p>
            ) : (
              signs.map((s) => (
                <div key={s.name} className="custom-sign-row">
                  <div>
                    <strong>{s.name}</strong>
                  </div>
                  <div className="custom-sign-meta">
                    <span className="clip-badge">
                      {s.sample_count} clip{s.sample_count !== 1 ? "s" : ""}
                    </span>
                    <button
                      className="delete-btn"
                      onClick={() => deleteSign(s.name)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Training & Model Status Card */}
        <div className="train-custom-card">
          <h3>Train Custom Signs</h3>
          <p>
            Save {samplesPerSession} clips in each of two recording sessions to
            train a sign.
          </p>
          <button
            type="button"
            className="train-btn"
            onClick={startTraining}
            disabled={
              !readyCount || trainingBusy || trainingRunning || recordingPending
            }
          >
            {trainingRunning || trainingBusy
              ? "Training in progress…"
              : "Train custom signs"}
          </button>
          <p className="training-readiness" role="status">
            {signs.length
              ? `${readyCount} of ${signs.length} signs ready to train`
              : "Name a sign and save its first recording to get started."}
          </p>
          {signs.length > 0 && (
            <ul className="training-signs">
              {signs.map((sign) => {
                const sessionCounts = Object.values(sign.session_samples || {});
                const completedSessions = sessionCounts.filter(
                  (count) => count >= samplesPerSession,
                ).length;
                const thisSession = sign.session_samples?.[sessionId] || 0;
                const needsNewSession =
                  thisSession >= samplesPerSession ||
                  (!thisSession && cleanName !== sign.name);
                const remaining = needsNewSession
                  ? samplesPerSession
                  : samplesPerSession - thisSession;
                return (
                  <li key={sign.name}>
                    <div>
                      <strong>{sign.name}</strong>
                      <span>
                        {sign.reserved
                          ? "Name belongs to standard ASL"
                          : sign.trained
                            ? "Ready for recognition"
                            : sign.training_ready
                              ? "Ready to train"
                              : `${completedSessions} of 2 sessions complete · ${sessionCounts.map((count) => `${count} clip${count === 1 ? "" : "s"}`).join(", ")}`}
                      </span>
                    </div>
                    {!sign.training_ready && !sign.reserved && (
                      <button
                        type="button"
                        className="session-btn"
                        disabled={recordingPending}
                        onClick={() => {
                          if (needsNewSession) startNewSession(sign.name);
                          else {
                            setSignName(sign.name);
                            signNameRef.current?.focus();
                          }
                        }}
                        aria-label={`Record more clips for ${sign.name}`}
                      >
                        {needsNewSession
                          ? "Start new session"
                          : `Record ${remaining} more clip${remaining === 1 ? "" : "s"}`}
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
          {trainingError && <p role="alert">{trainingError}</p>}

          {trainingRunning ? (
            <div className="training-status-box">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <strong>
                  {trainingState.phase === "preparing"
                    ? "Checking against ASL examples…"
                    : "Preparing custom signs…"}
                </strong>
                <span
                  style={{
                    color: "var(--lime)",
                    fontSize: 11,
                    fontWeight: 600,
                  }}
                >
                  IN PROGRESS
                </span>
              </div>
              <p
                style={{ margin: "4px 0 8px", fontSize: 12, color: "#cbdcd2" }}
              >
                {trainingState.message || "Preparing recordings…"}
              </p>
              {trainingState.max_epochs > 0 && (
                <div className="training-progress-track">
                  <div
                    className="training-progress-bar"
                    style={{
                      width: `${Math.round((trainingState.epoch / trainingState.max_epochs) * 100)}%`,
                    }}
                  />
                </div>
              )}
            </div>
          ) : trainingState.status === "complete" ? (
            <div className="model-success-banner">
              <strong>Custom recognition ready</strong>
              <p>{trainingState.message}</p>
              {trainingState.unvalidated_classes?.length > 0 && (
                <p>
                  Record more examples for{" "}
                  {trainingState.unvalidated_classes.join(", ")}.
                </p>
              )}
              <button
                type="button"
                className="btn-jump-studio"
                onClick={onOpenSigningStudio}
              >
                Open Signing Studio
              </button>
            </div>
          ) : trainingState.status === "failed" ? (
            <p role="alert">{trainingState.message}</p>
          ) : null}
        </div>
      </div>
    </section>
  );
}

export default CustomSignsStudio;
