import { useEffect, useMemo, useRef, useState } from "react";
import confetti from "canvas-confetti";

function triggerConfettiShower() {
  const duration = 3500;
  const end = Date.now() + duration;
  const colors = ["#1f6b4a", "#cbe86b", "#e0b034", "#4a90e2", "#f26457", "#2ecc71"];

  const frame = () => {
    confetti({
      particleCount: 5,
      angle: 60,
      spread: 70,
      origin: { x: 0, y: 0.15 },
      colors,
      zIndex: 10000,
    });
    confetti({
      particleCount: 5,
      angle: 120,
      spread: 70,
      origin: { x: 1, y: 0.15 },
      colors,
      zIndex: 10000,
    });
    confetti({
      particleCount: 8,
      spread: 120,
      startVelocity: 25,
      origin: { x: 0.5, y: 0.05 },
      colors,
      zIndex: 10000,
    });

    if (Date.now() < end) {
      requestAnimationFrame(frame);
    }
  };
  frame();
}

const pct = (value, digits = 1) => Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "Pending";
const title = (value = "") => value.split("-").map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" · ");

async function getJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

function Header({ ready, modelStatus, customModelActive, activeTab, onTabChange, isUnlocked, user, onOpenAuth, onLogout, progress }) {
  if (!isUnlocked) {
    return (
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">S</span>
          <span>SignScope</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          <button className="nav-tab-btn" onClick={() => onOpenAuth("login")}>
            Log In
          </button>
          <button
            className="primary-button"
            style={{ padding: "10px 20px", fontSize: "13px" }}
            onClick={() => onOpenAuth("register")}
          >
            Sign Up
          </button>
        </div>
      </header>
    );
  }

  return (
    <header className="topbar">
      <a className="brand" href="#top" onClick={(e) => { e.preventDefault(); onTabChange("signing"); }}>
        <span className="brand-mark">S</span>
        <span>SignScope</span>
      </a>
      <nav className="nav-tabs" aria-label="Main navigation">
        <button
          className={`nav-tab-btn ${activeTab === "signing" ? "active" : ""}`}
          onClick={() => onTabChange("signing")}
        >
          🖐️ Signing Studio
        </button>
        <button
          className={`nav-tab-btn ${activeTab === "learn" ? "active" : ""}`}
          onClick={() => onTabChange("learn")}
        >
          🎓 Learn ASL
        </button>
        <button
          className={`nav-tab-btn ${activeTab === "custom" ? "active" : ""}`}
          onClick={() => onTabChange("custom")}
        >
          ✨ Custom Signs
        </button>
        <button
          className={`nav-tab-btn ${activeTab === "diagnostics" ? "active" : ""}`}
          onClick={() => onTabChange("diagnostics")}
        >
          📊 Diagnostics
        </button>
      </nav>

      <div style={{ display: "flex", alignItems: "center", gap: "14px" }}>
        {user && !user.is_guest ? (
          <div className="user-profile-badge">
            <strong>👤 {user.username}</strong>
            <span>🏆 {progress?.mastered_count || 0} Mastered</span>
            <span>🌟 {user.xp || 0} XP</span>
            <button className="logout-btn" onClick={onLogout}>Log out</button>
          </div>
        ) : (
          <div className="user-profile-badge">
            <span>👤 Guest Mode</span>
            <button className="login-btn-top" onClick={() => onOpenAuth("login")}>Save Account</button>
            <button className="logout-btn" onClick={onLogout}>Exit</button>
          </div>
        )}

        <div className={`live-pill ${ready ? "" : "inactive"}`}>
          <span className="pulse" />
          {ready ? (customModelActive ? "Custom Ready" : modelStatus === "provisional_validation" ? "Preview ready" : "Ready") : "Training"}
        </div>
      </div>
    </header>
  );
}

function CameraDemo({ ready, health, customSigns = [] }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const stopTimerRef = useRef(null);
  const canvasRef = useRef(null);
  const lightCheckTimer = useRef(null);

  const [cameraOn, setCameraOn] = useState(false);
  const [recording, setRecording] = useState(false);
  const [clip, setClip] = useState(null);
  const [clipUrl, setClipUrl] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [lighting, setLighting] = useState({ level: "optimal", text: "Optimal Lighting ☀️" });

  useEffect(() => {
    if (!cameraOn || !videoRef.current || !streamRef.current) return;
    videoRef.current.srcObject = streamRef.current;
    videoRef.current.play().catch(() => {
      setMessage("The camera opened, but preview could not start. Reload the page and try again.");
    });

    const checkLighting = () => {
      if (!videoRef.current || !canvasRef.current) return;
      const v = videoRef.current;
      const c = canvasRef.current;
      if (v.videoWidth > 0 && v.videoHeight > 0) {
        c.width = 64;
        c.height = 36;
        const ctx = c.getContext("2d", { willReadFrequently: true });
        if (ctx) {
          ctx.drawImage(v, 0, 0, 64, 36);
          const data = ctx.getImageData(0, 0, 64, 36).data;
          let sum = 0;
          for (let i = 0; i < data.length; i += 4) {
            sum += data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
          }
          const avg = sum / (data.length / 4);
          if (avg < 80) {
            setLighting({ level: "dim", text: "Dim Lighting 🌙 · Adaptive CLAHE Active" });
          } else if (avg > 200) {
            setLighting({ level: "bright", text: "Bright Lighting ⚡ · Gamma Equalized" });
          } else {
            setLighting({ level: "optimal", text: "Good Lighting ☀️ · Pose Invariant" });
          }
        }
      }
    };

    lightCheckTimer.current = setInterval(checkLighting, 1200);
    return () => clearInterval(lightCheckTimer.current);
  }, [cameraOn]);

  const stopCamera = () => {
    clearTimeout(stopTimerRef.current);
    clearInterval(lightCheckTimer.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setRecording(false);
  };

  useEffect(() => () => {
    clearTimeout(stopTimerRef.current);
    clearInterval(lightCheckTimer.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  useEffect(() => () => {
    if (clipUrl) URL.revokeObjectURL(clipUrl);
  }, [clipUrl]);

  const startCamera = async () => {
    setMessage("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      setCameraOn(true);
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      const reason = error?.name === "NotAllowedError"
        ? "Camera permission was not granted. Allow camera access in browser settings and try again."
        : `The camera could not be opened${error?.message ? `: ${error.message}` : "."}`;
      setMessage(reason);
    }
  };

  const stopRecording = () => {
    clearTimeout(stopTimerRef.current);
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  };

  const startRecording = () => {
    if (!streamRef.current) return;
    setMessage("");
    setResult(null);
    chunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    const recorder = new MediaRecorder(streamRef.current, { mimeType });
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      const file = new File([blob], `sign-${Date.now()}.webm`, { type: "video/webm" });
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      setClip(file);
      setClipUrl(URL.createObjectURL(blob));
      setRecording(false);
    };
    recorder.start();
    setRecording(true);
    stopTimerRef.current = setTimeout(stopRecording, 3800);
  };

  const chooseFile = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (clipUrl) URL.revokeObjectURL(clipUrl);
    setClip(file);
    setClipUrl(URL.createObjectURL(file));
    setResult(null);
    setMessage("");
  };

  const recognize = async () => {
    if (!clip || !ready) return;
    setBusy(true);
    setMessage("");
    setResult(null);
    const body = new FormData();
    body.append("video", clip);
    try {
      const response = await fetch("/api/v1/predict", { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Recognition failed");
      setResult(payload);
    } catch (error) {
      setMessage(error.message);
    } finally {
      setBusy(false);
    }
  };

  const isCustomGloss = (gloss) => customSigns.some((cs) => cs.name === gloss);

  return (
    <section className="demo-section" id="recognize">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">01</span>
          <h2>Sign Studio</h2>
        </div>
        <p>Record or upload an isolated sign (2–4 seconds). Spatial coordinates normalize for lighting and camera position.</p>
      </div>
      <div className="demo-grid">
        <div className="capture-card">
          <div className="video-stage">
            {cameraOn ? (
              <>
                <video ref={videoRef} autoPlay muted playsInline />
                <canvas ref={canvasRef} style={{ display: "none" }} />
                <div className={`env-badge env-${lighting.level}`}>
                  <span className="env-dot" />
                  <span>{lighting.text}</span>
                </div>
              </>
            ) : clipUrl ? (
              <video src={clipUrl} controls playsInline />
            ) : (
              <div className="camera-placeholder">
                <span className="hand-symbol">✋</span>
                <strong>Your signing space</strong>
                <small>Keep hands and upper torso visible for invariant holistic tracking</small>
              </div>
            )}
            {recording && (
              <div className="recording-flag">
                <span /> Recording sign · captures ~3.5 seconds
              </div>
            )}
          </div>
          <div className="capture-actions">
            {!cameraOn ? (
              <button className="primary-control" onClick={startCamera}>Open camera</button>
            ) : recording ? (
              <button className="danger-control" onClick={stopRecording}>Stop recording</button>
            ) : (
              <>
                <button className="primary-control" onClick={startRecording}>Record sign</button>
                <button className="text-control" onClick={stopCamera}>Close camera</button>
              </>
            )}
            <label className="upload-control">
              Upload video
              <input type="file" accept="video/mp4,video/webm,video/quicktime,video/x-msvideo" onChange={chooseFile} />
            </label>
          </div>
          {clip && (
            <div className="selected-clip">
              <span>Selected</span>
              <strong>{clip.name}</strong>
              <button onClick={() => { setClip(null); setClipUrl(""); setResult(null); }}>Remove</button>
            </div>
          )}
        </div>
        <aside className="result-card">
          <span className="eyebrow">RECOGNITION</span>
          {!ready ? (
            <div className="locked-result">
              <span>◌</span>
              <h3>Model preparing</h3>
              <p>The model or custom signs are loading.</p>
              <div className="model-state">
                <span>Status</span>
                <strong>{title(health?.model_status) || "Initializing"}</strong>
              </div>
            </div>
          ) : !result ? (
            <div className="empty-result">
              <h3>Ready when you are</h3>
              <p>Record or upload a sign to test recognition across WLASL-100 and custom vocabulary.</p>
              {health?.model_version && (
                <div className="preview-notice">
                  <strong>Active Architecture</strong>
                  <span>{health.model_version}</span>
                </div>
              )}
            </div>
          ) : (
            <div className="prediction-result">
              <span className="result-label">{result.rejected ? "Low confidence" : "Recognized sign"}</span>
              <h3>
                {result.rejected ? "Not confident" : result.top1?.gloss}
                {!result.rejected && isCustomGloss(result.top1?.gloss) && <span className="custom-tag">Custom Sign</span>}
              </h3>
              <p>
                {result.rejected
                  ? `No prediction passed the ${pct(result.threshold, 0)} confidence threshold.`
                  : `${pct(result.top1?.score)} confidence · ${Math.round(result.latency_ms)} ms`}
              </p>
              {result.device_note && <small style={{ color: "#7a827d", display: "block", marginBottom: 12 }}>{result.device_note}</small>}
              <div className="rankings">
                {result.top5.map((item, index) => (
                  <div key={item.gloss}>
                    <span>
                      {index + 1}. {item.gloss}
                      {isCustomGloss(item.gloss) && <span className="custom-tag">Custom</span>}
                    </span>
                    <span>{pct(item.score)}</span>
                    <i style={{ width: `${Math.min(100, item.score * 100)}%` }} />
                  </div>
                ))}
              </div>
            </div>
          )}
          <button className="recognize-button" disabled={!ready || !clip || busy} onClick={recognize}>
            {busy ? "Recognizing with MediaPipe…" : ready ? "Recognize this sign" : "Waiting for model"}
          </button>
          {message && <p className="error-message" role="alert">{message}</p>}
        </aside>
      </div>
    </section>
  );
}

function CustomSignsStudio({ onSignsUpdated }) {
  const [signs, setSigns] = useState([]);
  const [signName, setSignName] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(3.5);
  const [previewBlob, setPreviewBlob] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [savingSample, setSavingSample] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [trainingState, setTrainingState] = useState({ status: "idle", phase: "idle", message: "" });
  const [trainingBusy, setTrainingBusy] = useState(false);

  const viewfinderVideoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const recordIntervalRef = useRef(null);
  const recordTimeoutRef = useRef(null);

  const loadSigns = async () => {
    try {
      const data = await getJson("/api/v1/custom/signs");
      setSigns(data.signs || []);
      if (data.training_state) setTrainingState(data.training_state);
      if (onSignsUpdated) onSignsUpdated(data.signs || []);
    } catch (e) {
      console.warn("Could not load custom signs:", e);
    }
  };

  useEffect(() => {
    loadSigns();
    const interval = setInterval(async () => {
      try {
        const st = await getJson("/api/v1/custom/status");
        setTrainingState(st);
        if (st.status === "complete" || st.status === "failed") {
          setTrainingBusy(false);
        }
      } catch (e) {}
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  // Viewfinder camera lifecycle
  useEffect(() => {
    if (!cameraActive || !viewfinderVideoRef.current || !streamRef.current) return;
    viewfinderVideoRef.current.srcObject = streamRef.current;
    viewfinderVideoRef.current.play().catch((err) => {
      console.warn("Viewfinder play error:", err);
    });
  }, [cameraActive, previewUrl]);

  const openCamera = async () => {
    setStatusMessage("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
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

  useEffect(() => () => {
    closeCamera();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, []);

  const cleanName = signName.trim().toLowerCase().replace(/\s+/g, "_");

  const startSampleRecording = () => {
    if (!cleanName) {
      setStatusMessage("Please enter a name for the sign above first (e.g. 'hello', 'coffee').");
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
      setStatusMessage("Clip recorded! Review the playback above. Keep it or retake?");
    };

    recorder.start();
    setIsRecording(true);
    setRecordingSeconds(3.5);

    const startTime = Date.now();
    recordIntervalRef.current = setInterval(() => {
      const elapsed = (Date.now() - startTime) / 1000;
      const remaining = Math.max(0, 3.5 - elapsed);
      setRecordingSeconds(Number(remaining.toFixed(1)));
    }, 100);

    recordTimeoutRef.current = setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, 3500);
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
    setStatusMessage(`Extracting landmarks and saving clip for '${cleanName}'...`);
    const form = new FormData();
    form.append("sign_name", cleanName);
    form.append("video", previewBlob, `${cleanName}.webm`);

    try {
      const res = await fetch("/api/v1/custom/record", { method: "POST", body: form });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Upload failed");
      setStatusMessage(`✓ Successfully added sample! Total clips for '${cleanName}': ${json.total_samples}. Record more or retake.`);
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
    if (!window.confirm(`Delete custom sign '${targetSign}' and all its recorded clips?`)) return;
    try {
      await fetch(`/api/v1/custom/signs/${encodeURIComponent(targetSign)}`, { method: "DELETE" });
      loadSigns();
    } catch (e) {
      alert("Failed to delete: " + e.message);
    }
  };

  const startTraining = async () => {
    setTrainingBusy(true);
    setStatusMessage("Launching custom model fine-tuning...");
    try {
      const res = await fetch("/api/v1/custom/train", { method: "POST" });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Training failed to start");
      setStatusMessage("Training started! See live progress below.");
    } catch (err) {
      setStatusMessage(`Error starting training: ${err.message}`);
      setTrainingBusy(false);
    }
  };

  const currentSignClips = signs.find((s) => s.name === cleanName)?.sample_count || 0;
  const totalCustomClips = signs.reduce((sum, s) => sum + s.sample_count, 0);

  return (
    <section className="custom-section" id="custom">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">02</span>
          <h2>Custom Sign Path</h2>
        </div>
        <p>Teach the recognizer custom signs. See yourself in the viewfinder, review each take, and fine-tune the model.</p>
      </div>

      <div className="custom-grid">
        <div className="custom-panel">
          <h3>Record & Review Sample Clips</h3>
          <p>Record 3–5 short takes of your sign. Review each recording before saving it to your dataset.</p>

          <div className="custom-form">
            <div className="custom-input-group">
              <label>1. Sign Name</label>
              <input
                type="text"
                placeholder="e.g. coffee, welcome, my_sign"
                value={signName}
                onChange={(e) => setSignName(e.target.value)}
                disabled={isRecording || savingSample}
              />
              {cleanName && (
                <small style={{ color: "#66726b", fontSize: 12 }}>
                  Saved clips for <strong>"{cleanName}"</strong>: {currentSignClips} {currentSignClips >= 3 ? "✓ (Great coverage)" : "(Recommend 3–5 clips)"}
                </small>
              )}
            </div>

            {/* Viewfinder / Recording Stage */}
            <div className="custom-stage">
              {previewUrl ? (
                <>
                  <div className="custom-review-notice">
                    <span>🎬 Review Mode · Check if your sign is clear and in-frame</span>
                  </div>
                  <video src={previewUrl} controls autoPlay loop playsInline />
                </>
              ) : cameraActive ? (
                <>
                  <video ref={viewfinderVideoRef} autoPlay muted playsInline className="mirrored" />
                  {isRecording && (
                    <div className="recording-flag">
                      <span /> Recording "{cleanName}" · {recordingSeconds}s remaining
                    </div>
                  )}
                </>
              ) : (
                <div className="custom-stage-empty">
                  <span className="hand-symbol" style={{ fontSize: 42 }}>📷</span>
                  <strong style={{ font: "400 20px 'Libre Caslon Display', serif" }}>Camera Viewfinder</strong>
                  <small style={{ color: "#a5b4ad" }}>Open camera to see your position and signing space before recording</small>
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
                  {savingSample ? "Extracting Landmarks & Saving…" : "✓ Keep & Save This Sample"}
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
                      style={{ background: isRecording ? "#a23e2a" : "var(--green)" }}
                      onClick={startSampleRecording}
                      disabled={isRecording}
                    >
                      {isRecording ? `Recording (${recordingSeconds}s)…` : "Record 3.5s Sample"}
                    </button>
                    <button className="text-control" onClick={closeCamera} disabled={isRecording}>
                      Close Camera
                    </button>
                  </>
                )}
              </div>
            )}
          </div>

          {statusMessage && (
            <p style={{ color: statusMessage.startsWith("✓") ? "var(--green)" : "#505f56", fontWeight: 500, fontSize: 13, background: "#f0ede4", padding: "10px 14px", borderRadius: 3 }}>
              {statusMessage}
            </p>
          )}

          <h4 style={{ margin: "22px 0 10px", fontSize: 12, textTransform: "uppercase", letterSpacing: ".08em", color: "#68716c" }}>
            Registered Custom Signs ({signs.length} signs · {totalCustomClips} total clips)
          </h4>
          <div className="custom-signs-list">
            {signs.length === 0 ? (
              <p style={{ color: "#8a948e", fontStyle: "italic", fontSize: 13 }}>No custom signs registered yet. Type a name and record above!</p>
            ) : (
              signs.map((s) => (
                <div key={s.name} className="custom-sign-row">
                  <div>
                    <strong>{s.name}</strong>
                    <div style={{ fontSize: 11, color: "#74817a", marginTop: 2 }}>
                      {s.sample_count >= 3 ? "✓ Good training dataset" : "Add more samples for best accuracy"}
                    </div>
                  </div>
                  <div className="custom-sign-meta">
                    <span className="clip-badge">{s.sample_count} clip{s.sample_count !== 1 ? "s" : ""}</span>
                    <button className="delete-btn" onClick={() => deleteSign(s.name)}>Delete</button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Training & Model Status Card */}
        <div className="train-custom-card">
          <span className="eyebrow" style={{ color: "var(--lime)" }}>FEW-SHOT MODEL ADAPTATION</span>
          <h3>Train Custom Model</h3>
          <p>
            Fine-tunes the expanded classification head while preserving all pre-trained WLASL-100 spatial-temporal representations.
          </p>

          <div style={{ background: "#213229", padding: "16px 20px", borderRadius: 3, marginBottom: 20 }}>
            <span style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: ".08em", color: "#8da297" }}>Training Dataset Summary</span>
            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 8, fontSize: 13 }}>
              <span>Custom signs to integrate:</span>
              <strong style={{ color: "var(--lime)" }}>{signs.length} sign{signs.length !== 1 ? "s" : ""}</strong>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 6, fontSize: 13 }}>
              <span>Total recorded samples:</span>
              <strong style={{ color: "var(--lime)" }}>{totalCustomClips} clips</strong>
            </div>
          </div>

          {trainingState.status === "running" ? (
            <div className="training-status-box">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong>{trainingState.phase === "extracting" ? "1. Extracting Landmarks…" : trainingState.phase === "preparing" ? "2. Preparing Model…" : "3. Training Epochs…"}</strong>
                <span style={{ color: "var(--lime)", fontSize: 11, fontWeight: 600 }}>IN PROGRESS</span>
              </div>
              <p style={{ margin: "4px 0 8px", fontSize: 12, color: "#cbdcd2" }}>
                {trainingState.message || "Fine-tuning model weights..."}
              </p>
              {trainingState.max_epochs > 0 && (
                <div className="training-progress-track">
                  <div
                    className="training-progress-bar"
                    style={{ width: `${Math.round((trainingState.epoch / trainingState.max_epochs) * 100)}%` }}
                  />
                </div>
              )}
              {trainingState.val_top1 > 0 && (
                <span style={{ fontSize: 11, color: "var(--lime)" }}>Validation Accuracy: {pct(trainingState.val_top1)}</span>
              )}
            </div>
          ) : trainingState.status === "complete" ? (
            <div className="model-success-banner">
              <strong>Custom Model Active ✓</strong>
              <p>{trainingState.message || "Model successfully fine-tuned with your custom signs."}</p>
              <a href="#recognize" className="btn-jump-studio">
                Test in Sign Studio Above <span>↗</span>
              </a>
            </div>
          ) : null}

          <button
            className="train-btn"
            onClick={startTraining}
            disabled={signs.length === 0 || trainingBusy || trainingState.status === "running"}
          >
            {trainingState.status === "running" ? "Training in progress…" : "Train Custom Model Now"}
          </button>
        </div>
      </div>
    </section>
  );
}

function Accuracy({ metrics }) {
  const benchmark = metrics?.landmark_benchmark;
  const dataset = metrics?.dataset;
  const total = dataset?.counts
    ? Object.values(dataset.counts).reduce((sum, split) => sum + (split.usable || 0), 0)
    : null;
  return (
    <section className="accuracy-section" id="accuracy">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">03</span>
          <h2>Measured accuracy</h2>
        </div>
        <p>Base landmark model on the WLASL-100 test split.</p>
      </div>
      <div className="accuracy-grid">
        <article className="accuracy-lead">
          <span>Test Top-1</span>
          <strong>{pct(benchmark?.test_top1)}</strong>
          <p>Correct as the first prediction</p>
        </article>
        <article>
          <span>Test Top-5</span>
          <strong>{pct(benchmark?.test_top5)}</strong>
          <p>Correct among the first five predictions</p>
        </article>
        <article>
          <span>Spatial Features</span>
          <strong>705-D</strong>
          <p>Position, Velocity, Acceleration, Distances</p>
        </article>
        <article>
          <span>Audited dataset</span>
          <strong>{total?.toLocaleString() ?? "—"}</strong>
          <p>{dataset?.training_eligible?.toLocaleString() ?? "—"} eligible training clips</p>
        </article>
      </div>
      <p className="accuracy-note">
        Adaptive CLAHE local-contrast enhancement and mid-shoulder coordinate scaling provide invariance against diverse camera angles, zoom, and poor illumination.
      </p>
    </section>
  );
}

function Training({ metrics }) {
  const state = metrics?.training || metrics;
  const progress = state?.progress;
  const job = state?.job;
  const processed = Number(progress?.samples_processed || 0);
  const total = Number(progress?.training_samples || progress?.validation_samples || 0);
  const progressPercent = total ? Math.min(100, Math.round((processed / total) * 100)) : 0;
  const best = useMemo(
    () => (metrics?.validation_runs || []).reduce((winner, run) => !winner || run.top1 > winner.top1 ? run : winner, null),
    [metrics]
  );
  return (
    <section className="training-section" id="training">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">04</span>
          <h2>Local Training Worker</h2>
        </div>
        <p>Live status of background training jobs on this machine.</p>
      </div>
      <article className="training-panel">
        <div className="run-meta">
          <div>
            <span className="run-kicker">CURRENT PIPELINE</span>
            <h3>{title(state?.experiment?.current_run) || "MediaPipe Spatial-Temporal BiLSTM"}</h3>
          </div>
          <div className={`state-badge ${job?.state === "running" ? "" : "inactive"}`}>
            {job?.state === "running" ? "Running locally" : job?.state || "Active"}
          </div>
        </div>
        <div className="progress-copy">
          <span>{progress?.phase === "training" ? `Epoch ${progress.epoch} · processing clips` : progress?.phase || "Worker ready"}</span>
          <span>{progressPercent}%</span>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${progressPercent}%` }} />
        </div>
        <div className="run-stats">
          <div>
            <span>Epoch</span>
            <strong>{progress?.epoch ? `${progress.epoch} / ${progress.max_epochs}` : "Ready"}</strong>
          </div>
          <div>
            <span>Target Frames</span>
            <strong>45 frames</strong>
          </div>
          <div>
            <span>Lighting Preprocessing</span>
            <strong>CLAHE + Auto-Gamma</strong>
          </div>
          <div>
            <span>Backbone</span>
            <strong>Spatial-Temporal BiLSTM</strong>
          </div>
        </div>
      </article>
    </section>
  );
}

function Vocabulary({ classes }) {
  const [query, setQuery] = useState("");
  const [filterCustom, setFilterCustom] = useState(false);

  const filtered = classes.filter((item) => {
    const matchesQuery = item.gloss.includes(query.trim().toLowerCase());
    const matchesCustom = !filterCustom || item.is_custom;
    return matchesQuery && matchesCustom;
  });

  return (
    <section className="vocabulary-section" id="vocabulary">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">05</span>
          <h2>Vocabulary ({classes.length} signs)</h2>
        </div>
        <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
          <button
            style={{
              padding: "6px 12px",
              border: "1px solid var(--line)",
              background: filterCustom ? "var(--green)" : "transparent",
              color: filterCustom ? "#fff" : "var(--ink)",
              fontSize: 12,
              borderRadius: 3,
              cursor: "pointer",
            }}
            onClick={() => setFilterCustom(!filterCustom)}
          >
            {filterCustom ? "Showing Custom Only ✓" : "Filter Custom Signs"}
          </button>
          <label className="search-box">
            <span>Search</span>
            <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Try: book, drink, help…" />
          </label>
        </div>
      </div>
      <div className="word-grid">
        {filtered.map((item) => (
          <span key={item.id}>
            <b>{String(item.id + 1).padStart(2, "0")}</b>
            {item.gloss}
            {item.is_custom && <span className="custom-tag">Custom</span>}
          </span>
        ))}
      </div>
      {!filtered.length && <p className="no-results">No vocabulary matches “{query}”.</p>}
    </section>
  );
}

function AuthModal({ isOpen, onClose, onAuthSuccess, initialMode = "login", onContinueGuest }) {
  const [isRegister, setIsRegister] = useState(initialMode === "register");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setIsRegister(initialMode === "register");
    setError("");
  }, [initialMode, isOpen]);

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const endpoint = isRegister ? "/api/v1/auth/register" : "/api/v1/auth/login";
      const payload = isRegister ? { username, email, password } : { username_or_email: username, password };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Authentication failed");
      }
      localStorage.setItem("asl_token", data.token);
      onAuthSuccess(data.user, data.token);
      onClose();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="auth-modal" onClick={(e) => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose}>✕</button>
        <h2>{isRegister ? "Create Account" : "Sign In"}</h2>
        <p>Save your sign language learning streak, mastered vocabulary, and custom signs.</p>

        <div className="auth-tabs">
          <button
            type="button"
            className={`auth-tab ${!isRegister ? "active" : ""}`}
            onClick={() => { setIsRegister(false); setError(""); }}
          >
            Log In
          </button>
          <button
            type="button"
            className={`auth-tab ${isRegister ? "active" : ""}`}
            onClick={() => { setIsRegister(true); setError(""); }}
          >
            Sign Up
          </button>
        </div>

        {error && <div className="api-alert" style={{ margin: "0 0 16px" }}>{error}</div>}

        <form className="auth-form" onSubmit={handleSubmit}>
          <div className="form-group">
            <label>{isRegister ? "Username" : "Username or Email"}</label>
            <input
              type="text"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="e.g. alex"
            />
          </div>

          {isRegister && (
            <div className="form-group">
              <label>Email Address</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
              />
            </div>
          )}

          <div className="form-group">
            <label>Password</label>
            <input
              type="password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
            />
          </div>

          <button type="submit" className="auth-submit" disabled={loading}>
            {loading ? "Processing..." : isRegister ? "Create Account" : "Log In"}
          </button>
        </form>

        <div className="guest-opt">
          <span>Just exploring? </span>
          <button
            type="button"
            className="guest-btn"
            onClick={() => {
              onClose();
              if (onContinueGuest) onContinueGuest();
            }}
          >
            Continue as Guest
          </button>
        </div>
      </div>
    </div>
  );
}

function LandingHero({ onOpenAuth, onContinueGuest }) {
  return (
    <section className="hero" style={{ textAlign: "center", maxWidth: "800px", margin: "70px auto 100px", padding: "40px 24px" }}>
      <div className="eyebrow" style={{ letterSpacing: "0.15em", color: "var(--green)" }}>AMERICAN SIGN LANGUAGE RECOGNITION & LEARNING</div>
      <h1 style={{ margin: "24px auto", fontSize: "clamp(46px, 7vw, 90px)" }}>
        See the sign.<br /><em>Find the word.</em>
      </h1>
      <p className="lede" style={{ margin: "0 auto 40px", maxWidth: "560px", color: "#59645e" }}>
        Learn 100+ American Sign Language words with real video demonstrations, receive instant kinematic AI feedback, and train your own custom signs.
      </p>
      <div style={{ display: "flex", gap: "16px", justifyContent: "center", alignItems: "center", flexWrap: "wrap" }}>
        <button
          className="primary-button"
          style={{ fontSize: "15px", padding: "16px 32px", cursor: "pointer" }}
          onClick={() => onOpenAuth("register")}
        >
          Sign Up
        </button>
        <button
          className="upload-control"
          style={{ fontSize: "15px", padding: "16px 32px", cursor: "pointer", background: "white" }}
          onClick={() => onOpenAuth("login")}
        >
          Log In
        </button>
      </div>
      <div style={{ marginTop: "24px" }}>
        <button
          className="text-control"
          style={{ fontSize: "13px", color: "#69716d", textDecoration: "underline", cursor: "pointer" }}
          onClick={onContinueGuest}
        >
          Or explore as guest
        </button>
      </div>
    </section>
  );
}

function HowToLearnFlowchart() {
  return (
    <div className="flowchart-container">
      <div className="flowchart-header">
        <div>
          <div className="eyebrow">A SIMPLE SIGNING ROUTINE</div>
          <h2>How to learn a sign</h2>
          <p>Follow the steps at your own pace. Repeat whenever you need.</p>
        </div>
        <div className="flowchart-time-badge">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="10"></circle>
            <polyline points="12 6 12 12 16 14"></polyline>
          </svg>
          <span>About 1 minute per sign</span>
        </div>
      </div>

      <div className="flowchart-steps-row">
        {/* Step 1 */}
        <div className="flowchart-step-wrapper">
          <div className="flowchart-step-card">
            <div className="flowchart-card-top">
              <div className="flowchart-icon-box">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="11" cy="11" r="8"></circle>
                  <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                </svg>
              </div>
              <span className="flowchart-step-num">01</span>
            </div>
            <h3>Choose a sign</h3>
            <p>Pick a word from your learning path.</p>
          </div>
          <div className="flowchart-connector-h" />
        </div>

        {/* Step 2 */}
        <div className="flowchart-step-wrapper">
          <div className="flowchart-step-card">
            <div className="flowchart-card-top">
              <div className="flowchart-icon-box">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path>
                  <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path>
                </svg>
              </div>
              <span className="flowchart-step-num">02</span>
            </div>
            <h3>Watch the demo</h3>
            <p>See the sign clearly, at a comfortable pace.</p>
          </div>
          <div className="flowchart-connector-h" />
        </div>

        {/* Step 3 */}
        <div className="flowchart-step-wrapper">
          <div className="flowchart-step-card">
            <div className="flowchart-card-top">
              <div className="flowchart-icon-box">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M18 11V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v3"></path>
                  <path d="M14 10V4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v6"></path>
                  <path d="M10 10.5V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v8"></path>
                  <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"></path>
                </svg>
              </div>
              <span className="flowchart-step-num">03</span>
            </div>
            <h3>Notice the details</h3>
            <p>Look at handshape, placement and movement.</p>
          </div>
          <div className="flowchart-connector-h" />
        </div>

        {/* Step 4 */}
        <div className="flowchart-step-wrapper">
          <div className="flowchart-step-card">
            <div className="flowchart-card-top">
              <div className="flowchart-icon-box">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"></path>
                </svg>
              </div>
              <span className="flowchart-step-num">04</span>
            </div>
            <h3>Try it yourself</h3>
            <p>Practice the sign and review your feedback.</p>
          </div>
        </div>
      </div>

      {/* Decision Node & Branches */}
      <div className="flowchart-branch-section">
        <div className="flowchart-stem-vertical" />
        <div className="flowchart-decision-pill">
          How did it feel?
        </div>
        <div className="flowchart-branch-fork">
          <div className="flowchart-fork-line-vert" />
          <div className="flowchart-fork-line-horiz">
            <div className="flowchart-fork-drop-left" />
            <div className="flowchart-fork-drop-right" />
          </div>
        </div>

        <div className="flowchart-outcomes-row">
          <div className="flowchart-outcome-card">
            <div className="flowchart-outcome-icon refresh">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path>
                <path d="M3 3v5h5"></path>
              </svg>
            </div>
            <div>
              <strong>Need another try?</strong>
              <p>Rewatch the demo and practice again.</p>
            </div>
          </div>

          <div className="flowchart-outcome-card">
            <div className="flowchart-outcome-icon check">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="20 6 9 17 4 12"></polyline>
              </svg>
            </div>
            <div>
              <strong>Feeling confident?</strong>
              <p>Mark the sign as practiced and keep going.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function LearningSpace({ curriculum, progress, onProgressUpdated, token }) {
  const [selectedLevelId, setSelectedLevelId] = useState("level-1");
  const [activeWord, setActiveWord] = useState(null);
  const [activeWordIdx, setActiveWordIdx] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);

  // Practice recorder state
  const webcamRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [countdown, setCountdown] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [recProgress, setRecProgress] = useState(0);
  const [evaluating, setEvaluating] = useState(false);
  const [evalResult, setEvalResult] = useState(null);
  const [evalError, setEvalError] = useState("");

  const currentLevel = useMemo(() => {
    if (!curriculum?.levels?.length) return null;
    return curriculum.levels.find((lvl) => lvl.id === selectedLevelId) || curriculum.levels[0];
  }, [curriculum, selectedLevelId]);

  const levelStats = useMemo(() => {
    if (!currentLevel?.words) return { mastered: 0, total: 0 };
    const signsMap = progress?.signs || {};
    let mastered = 0;
    for (const w of currentLevel.words) {
      if (signsMap[w.gloss.toLowerCase()]?.status === "mastered") {
        mastered++;
      }
    }
    return { mastered, total: currentLevel.words.length };
  }, [currentLevel, progress]);

  // Clean up camera on modal close
  const stopPracticeCamera = () => {
    clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (webcamRef.current) webcamRef.current.srcObject = null;
    setCameraActive(false);
    setCountdown(null);
    setIsRecording(false);
    setRecProgress(0);
  };

  const closePracticeModal = () => {
    stopPracticeCamera();
    setActiveWord(null);
    setEvalResult(null);
    setEvalError("");
  };

  const openPractice = (word, idx) => {
    setActiveWord(word);
    setActiveWordIdx(idx);
    setEvalResult(null);
    setEvalError("");
    setCountdown(null);
    setIsRecording(false);
  };

  // Start countdown and recording
  const startPracticeAttempt = async () => {
    setEvalResult(null);
    setEvalError("");
    try {
      if (!streamRef.current) {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 24, max: 24 },
            facingMode: "user",
          },
          audio: false,
        });
        streamRef.current = stream;
        setCameraActive(true);
      }
      if (webcamRef.current && streamRef.current) {
        webcamRef.current.srcObject = streamRef.current;
        await webcamRef.current.play().catch(() => {});
      }

      // 3-second countdown
      setCountdown(3);
      let count = 3;
      const cdTimer = setInterval(() => {
        count -= 1;
        if (count > 0) {
          setCountdown(count);
        } else {
          clearInterval(cdTimer);
          setCountdown(null);
          beginRecordClip();
        }
      }, 1000);
    } catch (err) {
      setEvalError("Could not access camera. Please allow camera permissions in your browser.");
    }
  };

  const beginRecordClip = () => {
    chunksRef.current = [];
    const stream = streamRef.current;
    if (!stream) return;

    let mimeType = "video/webm";
    if (!MediaRecorder.isTypeSupported("video/webm")) {
      if (MediaRecorder.isTypeSupported("video/mp4")) mimeType = "video/mp4";
    }

    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };

    recorder.onstop = async () => {
      const blob = new Blob(chunksRef.current, { type: mimeType });
      await submitAttempt(blob);
    };

    recorderRef.current = recorder;
    recorder.start(100);
    setIsRecording(true);
    setRecProgress(0);

    const startTime = Date.now();
    const durationMs = 2500;
    const progressInterval = setInterval(() => {
      const elapsed = Date.now() - startTime;
      const pct = Math.min(100, (elapsed / durationMs) * 100);
      setRecProgress(pct);
      if (elapsed >= durationMs) {
        clearInterval(progressInterval);
        if (recorder.state === "recording") {
          recorder.stop();
        }
        setIsRecording(false);
      }
    }, 50);
  };

  const submitAttempt = async (videoBlob) => {
    setEvaluating(true);
    setEvalError("");
    try {
      const fd = new FormData();
      fd.append("target_gloss", activeWord.gloss);
      fd.append("is_custom", activeWord.is_custom ? "true" : "false");
      fd.append("video", videoBlob, "attempt.webm");

      const headers = {};
      const storedToken = token || localStorage.getItem("asl_token");
      if (storedToken) {
        headers["Authorization"] = `Bearer ${storedToken}`;
      }

      const res = await fetch("/api/v1/learn/evaluate", {
        method: "POST",
        headers,
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Evaluation failed");
      }
      setEvalResult(data.evaluation);
      if (data.evaluation?.passed) {
        triggerConfettiShower();
      }
      if (data.user_progress || onProgressUpdated) onProgressUpdated();
    } catch (err) {
      setEvalError(err.message);
    } finally {
      setEvaluating(false);
    }
  };

  const handleNextSign = () => {
    if (!currentLevel?.words) return;
    const nextIdx = (activeWordIdx + 1) % currentLevel.words.length;
    const nextWord = currentLevel.words[nextIdx];
    openPractice(nextWord, nextIdx);
  };

  const signsMap = progress?.signs || {};

  if (!curriculum || !curriculum.levels || curriculum.levels.length === 0) {
    return (
      <section className="learning-section" style={{ textAlign: "center", padding: "80px 24px" }}>
        <div style={{ fontSize: "40px", marginBottom: "16px" }}>📚</div>
        <h2 style={{ font: "400 36px 'Libre Caslon Display', serif" }}>Loading ASL Curriculum...</h2>
        <p style={{ color: "#59645e", maxWidth: "480px", margin: "10px auto 24px" }}>
          Loading 100+ sign video demonstrations and curriculum levels.
        </p>
        <button
          className="primary-button"
          style={{ cursor: "pointer" }}
          onClick={() => onProgressUpdated()}
        >
          Retry Connection ↻
        </button>
      </section>
    );
  }

  return (
    <section className="learning-section">
      <div className="level-nav">
        {curriculum.levels.map((lvl) => (
          <button
            key={lvl.id}
            className={`level-chip ${lvl.id === selectedLevelId ? "active" : ""}`}
            onClick={() => setSelectedLevelId(lvl.id)}
          >
            <span>{lvl.icon || "📚"}</span>
            <span>{lvl.title}</span>
          </button>
        ))}
      </div>

      <div className="level-summary">
        <div className="level-info">
          <h2>{currentLevel?.title}</h2>
          <p>{currentLevel?.description}</p>
        </div>
        <div className="level-stats-bar">
          <div className="stat-pill mastered">
            🏆 {levelStats.mastered} / {levelStats.total} Mastered
          </div>
          <div className="stat-pill">
            🌟 {progress?.xp || 0} Total XP
          </div>
        </div>
      </div>

      <HowToLearnFlowchart />

      <div className="learning-grid">
        {currentLevel?.words?.map((word, idx) => {
          const userStatus = signsMap[word.gloss.toLowerCase()]?.status || "unseen";
          return (
            <div
              key={word.gloss}
              className="sign-card"
              onClick={() => openPractice(word, idx)}
            >
              <div>
                <strong>{word.gloss}</strong>
                {word.is_custom && <span className="custom-tag">Custom</span>}
                <p
                  style={{
                    margin: "8px 0 12px",
                    fontSize: "12px",
                    color: "#59645e",
                    lineHeight: "1.4",
                    overflow: "hidden",
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                  }}
                >
                  {word.tip}
                </p>
              </div>
              <div className="sign-meta">
                <span className={`status-badge ${userStatus}`}>
                  {userStatus === "mastered" ? "Mastered" : userStatus === "learning" ? "Practicing" : "New"}
                </span>
                <button
                  type="button"
                  className="practice-action-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    openPractice(word, idx);
                  }}
                >
                  Practice
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {activeWord && (
        <div className="modal-overlay" onClick={closePracticeModal}>
          <div className="practice-modal" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={closePracticeModal}>✕</button>

            <div className="practice-header">
              <div>
                <h2>{activeWord.gloss}</h2>
                <p>{currentLevel?.title} · Watch the reference clip, then click "Try Signing It".</p>
              </div>
              {signsMap[activeWord.gloss.toLowerCase()]?.status === "mastered" && (
                <span className="status-badge mastered">Mastered ✓</span>
              )}
            </div>

            <div className="practice-stage-grid">
              {/* Left Panel: Reference Video */}
              <div className="stage-panel">
                <h4>
                  <span>Reference Demonstration</span>
                  <div className="speed-selectors">
                    {[0.5, 0.75, 1.0].map((spd) => (
                      <button
                        key={spd}
                        className={`speed-chip ${playbackSpeed === spd ? "active" : ""}`}
                        onClick={() => setPlaybackSpeed(spd)}
                      >
                        {spd}x
                      </button>
                    ))}
                  </div>
                </h4>

                <div className="video-box">
                  <video
                    key={`${activeWord.gloss}-${playbackSpeed}`}
                    controls
                    loop
                    autoPlay
                    muted
                    playsInline
                    preload="auto"
                    ref={(el) => {
                      if (el) {
                        el.defaultMuted = true;
                        el.muted = true;
                        el.playbackRate = playbackSpeed;
                        el.play().catch(() => {});
                      }
                    }}
                  >
                    <source
                      src={`${activeWord.video_url}${activeWord.video_url.includes("?") ? "&" : "?"}v=h264_v2`}
                      type="video/mp4"
                    />
                    Your browser does not support HTML5 video.
                  </video>
                </div>

                <div className="tip-box">
                  <strong>💡 Signing Guidance</strong>
                  {activeWord.tip}
                </div>
              </div>

              {/* Right Panel: Practice Camera */}
              <div className="stage-panel">
                <h4>
                  <span>Your Camera Stream</span>
                  {cameraActive && (
                    <span style={{ color: "var(--green)", fontSize: "11px" }}>● Live Cam Ready</span>
                  )}
                </h4>

                <div className="video-box">
                  <video
                    ref={webcamRef}
                    playsInline
                    muted
                    style={{ transform: "scaleX(-1)" }}
                  />

                  {!cameraActive && (
                    <div className="camera-placeholder">
                      <span className="hand-symbol">🖐️</span>
                      <strong>Ready to practice?</strong>
                      <small>Click "Try Signing It" to open your camera</small>
                    </div>
                  )}

                  {countdown !== null && (
                    <div className="countdown-banner">
                      <strong>{countdown}</strong>
                    </div>
                  )}

                  {isRecording && (
                    <div
                      className="recording-bar"
                      style={{ width: `${recProgress}%` }}
                    />
                  )}
                </div>

                {evalError && <div className="api-alert" style={{ margin: 0 }}>{evalError}</div>}

                <button
                  className="primary-button"
                  style={{ justifyContent: "center", border: 0 }}
                  onClick={startPracticeAttempt}
                  disabled={evaluating || isRecording || countdown !== null}
                >
                  {evaluating ? "Analyzing kinematics..." : isRecording ? "Recording gesture... 🔴" : countdown !== null ? "Get ready..." : "🎥 Try Signing It"}
                </button>
              </div>
            </div>

            {/* Evaluation Result Feedback */}
            {evalResult && (
              <div className={`eval-card ${evalResult.passed ? "passed" : "failed"}`}>
                <div className="eval-card-header">
                  <h3>{evalResult.passed ? "🎉 Sign Mastered!" : "⚠️ Sign Needs Adjustment"}</h3>
                  <span style={{ fontWeight: 600, fontSize: "13px" }}>
                    Confidence: {(evalResult.confidence * 100).toFixed(1)}%
                  </span>
                </div>

                <p style={{ margin: 0, fontWeight: 600, color: evalResult.passed ? "var(--green)" : "#87570e" }}>
                  {evalResult.praise}
                </p>

                {evalResult.feedback && evalResult.feedback.length > 0 && (
                  <div style={{ marginTop: "4px" }}>
                    {!evalResult.passed && (
                      <div style={{ fontSize: "12px", fontWeight: "700", textTransform: "uppercase", letterSpacing: "0.06em", color: "#a23e2a", marginBottom: "8px" }}>
                        🔍 What was not correct:
                      </div>
                    )}
                    <ul className="eval-tips-list">
                      {evalResult.feedback.map((tip, idx) => (
                        <li key={idx} style={{ marginBottom: "6px" }}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="eval-actions">
                  {evalResult.passed ? (
                    <button className="next-sign-btn" onClick={handleNextSign}>
                      Learn Next Sign
                    </button>
                  ) : (
                    <button className="retry-sign-btn" onClick={startPracticeAttempt}>
                      Try Again ↺
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState("signing");
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState("login");
  const [guestEntered, setGuestEntered] = useState(false);
  const [token, setToken] = useState(localStorage.getItem("asl_token") || "");
  const [user, setUser] = useState({ is_guest: true, username: "Guest", xp: 0 });
  const [userProgress, setUserProgress] = useState({ mastered_count: 0, xp: 0, signs: {} });
  const [curriculum, setCurriculum] = useState(null);

  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [classes, setClasses] = useState([]);
  const [customSigns, setCustomSigns] = useState([]);
  const [apiError, setApiError] = useState("");

  const isAuthenticated = Boolean(token && user && !user.is_guest);
  const isUnlocked = isAuthenticated || guestEntered;

  const fetchUserData = async (currentToken) => {
    try {
      const authHeaders = currentToken ? { Authorization: `Bearer ${currentToken}` } : {};
      const [userRes, progRes] = await Promise.all([
        fetch("/api/v1/auth/me", { headers: authHeaders }).then((r) => r.json()).catch(() => ({ user: { is_guest: true } })),
        fetch("/api/v1/learn/progress", { headers: authHeaders }).then((r) => r.json()).catch(() => ({ mastered_count: 0, signs: {} })),
      ]);
      if (userRes?.user) setUser(userRes.user);
      if (progRes) setUserProgress(progRes);
    } catch {
      // Ignore background auth error
    }
  };

  const refreshData = async () => {
    try {
      const [nextHealth, nextMetrics, vocabulary, customData, currData] = await Promise.all([
        getJson("/api/v1/health"),
        getJson("/api/v1/metrics"),
        getJson("/api/v1/classes"),
        getJson("/api/v1/custom/signs").catch(() => ({ signs: [] })),
        getJson("/api/v1/learn/curriculum").catch(() => null),
      ]);
      setHealth(nextHealth);
      setMetrics(nextMetrics);
      setClasses(vocabulary.classes || []);
      setCustomSigns(customData.signs || []);
      if (currData) setCurriculum(currData);
      setApiError("");
    } catch (error) {
      setApiError(error.message);
    }
  };

  useEffect(() => {
    refreshData();
    fetchUserData(token);
    const timer = setInterval(() => {
      refreshData();
      if (token) fetchUserData(token);
    }, 7000);
    return () => clearInterval(timer);
  }, [token]);

  const handleAuthSuccess = (newUser, newToken) => {
    setUser(newUser);
    setToken(newToken);
    setGuestEntered(false);
    setActiveTab("signing");
    fetchUserData(newToken);
  };

  const handleLogout = () => {
    localStorage.removeItem("asl_token");
    setToken("");
    setGuestEntered(false);
    setUser({ is_guest: true, username: "Guest", xp: 0 });
    setUserProgress({ mastered_count: 0, xp: 0, signs: {} });
  };

  const ready = Boolean(health?.model_loaded);

  // Flow 1: Not logged in / unlocked -> Show minimal landing page only
  if (!isUnlocked) {
    return (
      <>
        <Header
          ready={ready}
          modelStatus={health?.model_status}
          customModelActive={health?.custom_model_active}
          isUnlocked={false}
          onOpenAuth={(mode) => {
            setAuthMode(mode || "login");
            setAuthModalOpen(true);
          }}
        />

        <AuthModal
          isOpen={authModalOpen}
          initialMode={authMode}
          onClose={() => setAuthModalOpen(false)}
          onAuthSuccess={handleAuthSuccess}
          onContinueGuest={() => {
            setGuestEntered(true);
            setActiveTab("signing");
          }}
        />

        <main id="top">
          <LandingHero
            onOpenAuth={(mode) => {
              setAuthMode(mode || "login");
              setAuthModalOpen(true);
            }}
            onContinueGuest={() => {
              setGuestEntered(true);
              setActiveTab("signing");
            }}
          />
        </main>

        <footer>
          <span>SignScope ASL Recognition & Learning Space</span>
          <span>Practice videos are processed by the app server</span>
        </footer>
      </>
    );
  }

  // Flow 2: Logged in / Guest unlocked -> Show full app
  return (
    <>
      <Header
        ready={ready}
        modelStatus={health?.model_status}
        customModelActive={health?.custom_model_active}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        isUnlocked={true}
        user={user}
        onOpenAuth={(mode) => {
          setAuthMode(mode || "login");
          setAuthModalOpen(true);
        }}
        onLogout={handleLogout}
        progress={userProgress}
      />

      <AuthModal
        isOpen={authModalOpen}
        initialMode={authMode}
        onClose={() => setAuthModalOpen(false)}
        onAuthSuccess={handleAuthSuccess}
      />

      <main id="top">
        {apiError && <div className="api-alert">Backend note: {apiError}</div>}

        {/* Tab 1: Interactive Learning Space */}
        {activeTab === "learn" && (
          <LearningSpace
            curriculum={curriculum}
            progress={userProgress}
            onProgressUpdated={() => {
              fetchUserData(token);
              refreshData();
            }}
            token={token}
          />
        )}

        {/* Tab 2: Signing Studio (Live Inference & Video Upload) */}
        {activeTab === "signing" && (
          <section style={{ paddingTop: "20px" }}>
            <CameraDemo ready={ready} health={health} customSigns={customSigns} />
          </section>
        )}

        {/* Tab 3: Custom Sign Studio */}
        {activeTab === "custom" && (
          <section style={{ paddingTop: "20px" }}>
            <CustomSignsStudio onSignsUpdated={setCustomSigns} />
          </section>
        )}

        {/* Tab 4: Accuracy, Diagnostics & Vocabulary */}
        {activeTab === "diagnostics" && (
          <>
            <Accuracy metrics={metrics} />
            <Training metrics={metrics} />
            <Vocabulary classes={classes} />
            <section className="limitations">
              <span className="section-number">06</span>
              <div>
                <h2>How it works & limits</h2>
                <p>
                  The system analyzes isolated sign gestures. Hand and upper-body keypoints are normalized with CLAHE contrast compensation and mid-shoulder centering to resist lighting shifts and camera distance.
                </p>
              </div>
            </section>
          </>
        )}
      </main>

      <footer>
        <span>SignScope ASL Recognition & Learning Space</span>
        <span>Custom sign recordings are stored in the shared studio</span>
      </footer>
    </>
  );
}

export default App;
