import { useEffect, useMemo, useRef, useState } from "react";

const pct = (value, digits = 1) => Number.isFinite(value) ? `${(value * 100).toFixed(digits)}%` : "Pending";
const title = (value = "") => value.split("-").map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" · ");

async function getJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
}

function Header({ ready, modelStatus }) {
  return <header className="topbar">
    <a className="brand" href="#top"><span className="brand-mark">S</span><span>SignScope</span></a>
    <nav aria-label="Main navigation">
      <a href="#recognize">Recognize</a><a href="#accuracy">Accuracy</a><a href="#training">Training</a><a href="#vocabulary">Vocabulary</a>
    </nav>
    <div className={`live-pill ${ready ? "" : "inactive"}`}><span className="pulse" />{ready ? modelStatus === "provisional_validation" ? "Preview ready" : "Model ready" : "Model training"}</div>
  </header>;
}

function CameraDemo({ ready, health }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const stopTimerRef = useRef(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [recording, setRecording] = useState(false);
  const [clip, setClip] = useState(null);
  const [clipUrl, setClipUrl] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  useEffect(() => {
    if (!cameraOn || !videoRef.current || !streamRef.current) return;
    videoRef.current.srcObject = streamRef.current;
    videoRef.current.play().catch(() => {
      setMessage("The camera opened, but the preview could not start. Reload the page and try again.");
    });
  }, [cameraOn]);

  const stopCamera = () => {
    clearTimeout(stopTimerRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setRecording(false);
  };

  useEffect(() => () => {
    clearTimeout(stopTimerRef.current);
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  useEffect(() => () => {
    if (clipUrl) URL.revokeObjectURL(clipUrl);
  }, [clipUrl]);

  const startCamera = async () => {
    setMessage("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
      streamRef.current = stream;
      setCameraOn(true);
    } catch (error) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      const reason = error?.name === "NotAllowedError"
        ? "Camera permission was not granted. Allow camera access in Chrome and try again."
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
    setMessage(""); setResult(null); chunksRef.current = [];
    const recorder = new MediaRecorder(streamRef.current, { mimeType: MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm" });
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => { if (event.data.size) chunksRef.current.push(event.data); };
    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: "video/webm" });
      const file = new File([blob], `sign-${Date.now()}.webm`, { type: "video/webm" });
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      setClip(file); setClipUrl(URL.createObjectURL(blob)); setRecording(false);
    };
    recorder.start(); setRecording(true);
    stopTimerRef.current = setTimeout(stopRecording, 4000);
  };

  const chooseFile = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (clipUrl) URL.revokeObjectURL(clipUrl);
    setClip(file); setClipUrl(URL.createObjectURL(file)); setResult(null); setMessage("");
  };

  const recognize = async () => {
    if (!clip || !ready) return;
    setBusy(true); setMessage(""); setResult(null);
    const body = new FormData(); body.append("video", clip);
    try {
      const response = await fetch("/api/v1/predict", { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Recognition failed");
      setResult(payload);
    } catch (error) { setMessage(error.message); }
    finally { setBusy(false); }
  };

  return <section className="demo-section" id="recognize">
    <div className="section-heading split-heading">
      <div><span className="section-number">01</span><h2>Try a sign</h2></div>
      <p>Record one isolated sign for 2–4 seconds, or upload a short clip.</p>
    </div>
    <div className="demo-grid">
      <div className="capture-card">
        <div className="video-stage">
          {cameraOn ? <video ref={videoRef} autoPlay muted playsInline /> : clipUrl ? <video src={clipUrl} controls playsInline /> : <div className="camera-placeholder"><span className="hand-symbol">✋</span><strong>Your signing space</strong><small>Keep your hands and upper body visible</small></div>}
          {recording && <div className="recording-flag"><span /> Recording · stops at 4 seconds</div>}
        </div>
        <div className="capture-actions">
          {!cameraOn ? <button className="primary-control" onClick={startCamera}>Open camera</button> : recording ? <button className="danger-control" onClick={stopRecording}>Stop recording</button> : <><button className="primary-control" onClick={startRecording}>Record sign</button><button className="text-control" onClick={stopCamera}>Close camera</button></>}
          <label className="upload-control">Upload video<input type="file" accept="video/mp4,video/webm,video/quicktime,video/x-msvideo" onChange={chooseFile} /></label>
        </div>
        {clip && <div className="selected-clip"><span>Selected</span><strong>{clip.name}</strong><button onClick={() => { setClip(null); setClipUrl(""); setResult(null); }}>Remove</button></div>}
      </div>
      <aside className="result-card">
        <span className="eyebrow">RECOGNITION</span>
        {!ready ? <div className="locked-result"><span>◌</span><h3>Model evaluation in progress</h3><p>The website is working, but predictions unlock only after the validation-selected model is calibrated and exported.</p><div className="model-state"><span>Current phase</span><strong>{title(health?.training?.experiment?.current_run) || "Training"}</strong></div></div>
          : !result ? <div className="empty-result"><h3>Ready when you are</h3><p>Record or upload a clip, then ask the evaluated model to recognize it.</p>{health?.model_status === "provisional_validation" && <div className="preview-notice"><strong>Validation preview</strong><span>{pct(health?.validation_metrics?.top1)} Top-1 · final training continues</span></div>}</div>
          : <div className="prediction-result"><span className="result-label">{result.rejected ? "Low confidence" : "Recognized sign"}</span><h3>{result.rejected ? "Not confident" : result.top1?.gloss}</h3><p>{result.rejected ? `No prediction passed the ${pct(result.threshold, 0)} confidence threshold.` : `${pct(result.top1?.score)} confidence · ${Math.round(result.latency_ms)} ms`}</p><div className="rankings">{result.top5.map((item, index) => <div key={item.gloss}><span>{index + 1}. {item.gloss}</span><span>{pct(item.score)}</span><i style={{ width: `${item.score * 100}%` }} /></div>)}</div></div>}
        <button className="recognize-button" disabled={!ready || !clip || busy} onClick={recognize}>{busy ? "Recognizing…" : ready ? "Recognize this sign" : "Waiting for evaluated model"}</button>
        {message && <p className="error-message" role="alert">{message}</p>}
      </aside>
    </div>
  </section>;
}

function Training({ metrics }) {
  const state = metrics?.training || metrics;
  const progress = state?.progress;
  const job = state?.job;
  const processed = Number(progress?.samples_processed || 0);
  const total = Number(progress?.training_samples || progress?.validation_samples || 0);
  const progressPercent = total ? Math.min(100, Math.round(processed / total * 100)) : 0;
  const best = useMemo(() => (metrics?.validation_runs || []).reduce((winner, run) => !winner || run.top1 > winner.top1 ? run : winner, null), [metrics]);
  return <section className="training-section" id="training">
    <div className="section-heading split-heading"><div><span className="section-number">03</span><h2>Training now</h2></div><p>Live status from the local M2 training worker.</p></div>
    <article className="training-panel">
      <div className="run-meta"><div><span className="run-kicker">CURRENT EXPERIMENT</span><h3>{title(state?.experiment?.current_run) || "Preparing experiment"}</h3></div><div className={`state-badge ${job?.state === "running" ? "" : "inactive"}`}>{job?.state === "running" ? "Running locally" : job?.state || "Idle"}</div></div>
      <div className="progress-copy"><span>{progress?.phase === "training" ? `Epoch ${progress.epoch} · processing clips` : progress?.phase || "Waiting for worker"}</span><span>{progressPercent}%</span></div>
      <div className="progress-track"><div className="progress-fill" style={{ width: `${progressPercent}%` }} /></div>
      <div className="run-stats"><div><span>Epoch</span><strong>{progress?.epoch ? `${progress.epoch} / ${progress.max_epochs}` : "—"}</strong></div><div><span>Samples</span><strong>{total ? `${processed.toLocaleString()} / ${total.toLocaleString()}` : "—"}</strong></div><div><span>Best validation Top-1</span><strong>{pct(best?.top1)}</strong></div><div><span>Frames per clip</span><strong>{progress?.frames || "—"}</strong></div></div>
    </article>
  </section>;
}

function Accuracy({ metrics }) {
  const best = (metrics?.validation_runs || []).reduce((winner, run) => !winner || run.top1 > winner.top1 ? run : winner, null);
  const dataset = metrics?.dataset;
  const total = dataset?.counts ? Object.values(dataset.counts).reduce((sum, split) => sum + (split.usable || 0), 0) : 2038;
  return <section className="accuracy-section" id="accuracy">
    <div className="section-heading split-heading"><div><span className="section-number">02</span><h2>Measured accuracy</h2></div><p>Validation guides model selection. The test set remains untouched until the recipe is frozen.</p></div>
    <div className="accuracy-grid">
      <article className="accuracy-lead"><span>Best validation Top-1</span><strong>{pct(best?.top1)}</strong><p>{best ? title(best.run) : "Waiting for a completed validation run"}</p></article>
      <article><span>Validation Top-5</span><strong>{pct(best?.top5)}</strong><p>PRD target: 55%</p></article>
      <article><span>PRD Top-1 target</span><strong>30%</strong><p>{best ? `${Math.max(0, 30 - best.top1 * 100).toFixed(1)} points still to gain` : "Evaluation pending"}</p></article>
      <article><span>Audited dataset</span><strong>{total.toLocaleString()}</strong><p>{dataset?.training_eligible?.toLocaleString() || "1,435"} eligible training clips</p></article>
    </div>
    <p className="accuracy-note">These are validation results, not webcam accuracy. Held-out webcam accuracy remains pending because signer recordings have not been collected.</p>
  </section>;
}

function Vocabulary({ classes }) {
  const [query, setQuery] = useState("");
  const filtered = classes.filter((item) => item.gloss.includes(query.trim().toLowerCase()));
  return <section className="vocabulary-section" id="vocabulary">
    <div className="section-heading split-heading"><div><span className="section-number">04</span><h2>100-word vocabulary</h2></div><label className="search-box"><span>Search</span><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Try: book, help, family…" /></label></div>
    <div className="word-grid">{filtered.map((item) => <span key={item.id}><b>{String(item.id + 1).padStart(2, "0")}</b>{item.gloss}</span>)}</div>
    {!filtered.length && <p className="no-results">No supported gloss matches “{query}”.</p>}
  </section>;
}

function App() {
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [classes, setClasses] = useState([]);
  const [apiError, setApiError] = useState("");
  useEffect(() => {
    let active = true;
    const refresh = async () => {
      try {
        const [nextHealth, nextMetrics, vocabulary] = await Promise.all([getJson("/api/v1/health"), getJson("/api/v1/metrics"), getJson("/api/v1/classes")]);
        if (active) { setHealth(nextHealth); setMetrics(nextMetrics); setClasses(vocabulary.classes); setApiError(""); }
      } catch (error) { if (active) setApiError(error.message); }
    };
    refresh(); const timer = setInterval(refresh, 5000);
    return () => { active = false; clearInterval(timer); };
  }, []);
  const ready = Boolean(health?.model_loaded);
  return <>
    <Header ready={ready} modelStatus={health?.model_status} />
    <main id="top">
      {apiError && <div className="api-alert">Backend is reconnecting: {apiError}</div>}
      <section className="hero"><div className="eyebrow">WLASL-100 · PRIVATE LOCAL RECOGNITION</div><h1>See the sign.<br /><em>Find the word.</em></h1><p className="lede">Record or upload one isolated American Sign Language word. The evaluated MobileNetV2–LSTM model returns its best matches or rejects uncertain clips.</p><div className="hero-actions"><a className="primary-button" href="#recognize">Open recognition studio <span>↘</span></a><span className="local-address">localhost:5134</span></div></section>
      <CameraDemo ready={ready} health={health} />
      <Accuracy metrics={metrics} />
      <Training metrics={metrics} />
      <Vocabulary classes={classes} />
      <section className="limitations"><span className="section-number">05</span><div><h2>What this model knows</h2><p>It recognizes one isolated sign from the 100-word vocabulary. It does not translate continuous sentences, understand custom signs, or guarantee correct results across every signer and recording condition. Low confidence produces an explicit rejection.</p></div></section>
    </main>
    <footer><span>SignScope / WLASL-100 research build</span><span>Video stays local to this computer</span></footer>
  </>;
}

export default App;
