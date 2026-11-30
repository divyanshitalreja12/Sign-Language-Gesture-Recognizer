import { useEffect, useRef, useState } from "react";
import { pct, title } from "../../shared/format";

const STUDIO_RECORDING_MS = 3800;

function SigningStudio({ ready, health }) {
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
  const [recognitionMode, setRecognitionMode] = useState("asl");
  const customReady = Boolean(health?.custom_model_active);

  useEffect(() => {
    if (!customReady) setRecognitionMode("asl");
  }, [customReady]);
  const [message, setMessage] = useState("");
  const [lighting, setLighting] = useState({
    level: "optimal",
    text: "Optimal Lighting ☀️",
  });

  useEffect(() => {
    if (!cameraOn || !videoRef.current || !streamRef.current) return;
    videoRef.current.srcObject = streamRef.current;
    videoRef.current.play().catch(() => {
      setMessage(
        "The camera opened, but preview could not start. Reload the page and try again.",
      );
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
            setLighting({
              level: "dim",
              text: "Dim Lighting 🌙 · Adaptive CLAHE Active",
            });
          } else if (avg > 200) {
            setLighting({
              level: "bright",
              text: "Bright Lighting ⚡ · Gamma Equalized",
            });
          } else {
            setLighting({
              level: "optimal",
              text: "Good Lighting ☀️ · Pose Invariant",
            });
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

  useEffect(
    () => () => {
      clearTimeout(stopTimerRef.current);
      clearInterval(lightCheckTimer.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  useEffect(
    () => () => {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
    },
    [clipUrl],
  );

  const startCamera = async () => {
    setMessage("");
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
      setCameraOn(true);
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      const reason =
        error?.name === "NotAllowedError"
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
      const file = new File([blob], `sign-${Date.now()}.webm`, {
        type: "video/webm",
      });
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      setClip(file);
      setClipUrl(URL.createObjectURL(blob));
      setRecording(false);
    };
    recorder.start();
    setRecording(true);
    stopTimerRef.current = setTimeout(stopRecording, STUDIO_RECORDING_MS);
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
    if (recognitionMode === "custom") body.append("custom", "true");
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

  const customResult = result?.recognition_mode === "custom";
  const visibleResult =
    customResult && result.model_revision !== health?.custom_model_revision
      ? null
      : result;

  return (
    <section className="demo-section" id="recognize">
      <div className="section-heading split-heading">
        <div>
          <span className="section-number">01</span>
          <h2>Sign Studio</h2>
        </div>
        <p>
          Record or upload an isolated sign (2–4 seconds). Spatial coordinates
          normalize for lighting and camera position.
        </p>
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
                <small>
                  Keep hands and upper torso visible for invariant holistic
                  tracking
                </small>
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
              <button className="primary-control" onClick={startCamera}>
                Open camera
              </button>
            ) : recording ? (
              <button className="danger-control" onClick={stopRecording}>
                Stop recording
              </button>
            ) : (
              <>
                <button className="primary-control" onClick={startRecording}>
                  Record sign
                </button>
                <button className="text-control" onClick={stopCamera}>
                  Close camera
                </button>
              </>
            )}
            <label className="upload-control">
              Upload video
              <input
                type="file"
                accept="video/mp4,video/webm,video/quicktime,video/x-msvideo"
                onChange={chooseFile}
              />
            </label>
          </div>
          {clip && (
            <div className="selected-clip">
              <span>Selected</span>
              <strong>{clip.name}</strong>
              <button
                onClick={() => {
                  setClip(null);
                  setClipUrl("");
                  setResult(null);
                }}
              >
                Remove
              </button>
            </div>
          )}
        </div>
        <aside className="result-card">
          <span className="eyebrow">RECOGNITION</span>
          <label className="recognition-mode">
            <span>Recognition mode</span>
            <select
              value={recognitionMode}
              disabled={busy}
              onChange={(event) => {
                setRecognitionMode(event.target.value);
                setResult(null);
                setMessage("");
              }}
            >
              <option value="asl">Standard ASL</option>
              <option value="custom" disabled={!customReady}>
                Custom signs
              </option>
            </select>
          </label>
          {!ready ? (
            <div className="locked-result">
              <span>◌</span>
              <h3>Model preparing</h3>
              <p>The ASL model is loading.</p>
              <div className="model-state">
                <span>Status</span>
                <strong>{title(health?.model_status) || "Initializing"}</strong>
              </div>
            </div>
          ) : !visibleResult ? (
            <div className="empty-result">
              <h3>Ready when you are</h3>
              <p>
                {recognitionMode === "custom"
                  ? "Record or upload one of your trained custom signs."
                  : "Record or upload a sign from the WLASL-100 vocabulary."}
              </p>
              {health?.model_version && (
                <div className="preview-notice">
                  <strong>Active Architecture</strong>
                  <span>{health.model_version}</span>
                </div>
              )}
            </div>
          ) : (
            <div className="prediction-result">
              <span className="result-label">
                {result.rejected ? "Low confidence" : "Recognized sign"}
              </span>
              <h3>
                {result.rejected ? "Not confident" : result.top1?.gloss}
                {!result.rejected && customResult && (
                  <span className="custom-tag">Custom Sign</span>
                )}
              </h3>
              <p>
                {result.rejected
                  ? customResult
                    ? "No trained custom sign matched this recording."
                    : `No prediction passed the ${pct(result.threshold, 0)} confidence threshold.`
                  : `${pct(result.top1?.score)} ${customResult ? "match score" : "confidence"} · ${Math.round(result.latency_ms)} ms`}
              </p>
              {result.device_note && (
                <small
                  style={{
                    color: "#7a827d",
                    display: "block",
                    marginBottom: 12,
                  }}
                >
                  {result.device_note}
                </small>
              )}
              <div className="rankings">
                {result.top5.map((item, index) => (
                  <div key={item.gloss}>
                    <span>
                      {index + 1}. {item.gloss}
                      {customResult && (
                        <span className="custom-tag">Custom</span>
                      )}
                    </span>
                    <span>{pct(item.score)}</span>
                    <i
                      style={{ width: `${Math.min(100, item.score * 100)}%` }}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}
          <button
            className="recognize-button"
            disabled={!ready || !clip || busy}
            onClick={recognize}
          >
            {busy
              ? "Recognizing with MediaPipe…"
              : ready
                ? "Recognize this sign"
                : "Waiting for model"}
          </button>
          {message && (
            <p className="error-message" role="alert">
              {message}
            </p>
          )}
        </aside>
      </div>
    </section>
  );
}

export default SigningStudio;
