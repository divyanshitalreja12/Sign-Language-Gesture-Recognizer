import { useMemo, useRef, useState } from "react";
import { triggerConfettiShower } from "./confetti";
import HowToLearnFlowchart from "./HowToLearnFlowchart";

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
    return (
      curriculum.levels.find((lvl) => lvl.id === selectedLevelId) ||
      curriculum.levels[0]
    );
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
    } catch {
      setEvalError(
        "Could not access camera. Please allow camera permissions in your browser.",
      );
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

    const recorder = new MediaRecorder(
      stream,
      mimeType ? { mimeType } : undefined,
    );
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
      <section
        className="learning-section"
        style={{ textAlign: "center", padding: "80px 24px" }}
      >
        <div style={{ fontSize: "40px", marginBottom: "16px" }}>📚</div>
        <h2 style={{ font: "400 36px 'Libre Caslon Display', serif" }}>
          Loading ASL Curriculum...
        </h2>
        <p
          style={{
            color: "#59645e",
            maxWidth: "480px",
            margin: "10px auto 24px",
          }}
        >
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
          <div className="stat-pill">🌟 {progress?.xp || 0} Total XP</div>
        </div>
      </div>

      <HowToLearnFlowchart />

      <div className="learning-grid">
        {currentLevel?.words?.map((word, idx) => {
          const userStatus =
            signsMap[word.gloss.toLowerCase()]?.status || "unseen";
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
                  {userStatus === "mastered"
                    ? "Mastered"
                    : userStatus === "learning"
                      ? "Practicing"
                      : "New"}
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
            <button className="modal-close" onClick={closePracticeModal}>
              ✕
            </button>

            <div className="practice-header">
              <div>
                <h2>{activeWord.gloss}</h2>
                <p>
                  {currentLevel?.title} · Watch the reference clip, then click
                  "Try Signing It".
                </p>
              </div>
              {signsMap[activeWord.gloss.toLowerCase()]?.status ===
                "mastered" && (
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
                    <span style={{ color: "var(--green)", fontSize: "11px" }}>
                      ● Live Cam Ready
                    </span>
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

                {evalError && (
                  <div className="api-alert" style={{ margin: 0 }}>
                    {evalError}
                  </div>
                )}

                <button
                  className="primary-button"
                  style={{ justifyContent: "center", border: 0 }}
                  onClick={startPracticeAttempt}
                  disabled={evaluating || isRecording || countdown !== null}
                >
                  {evaluating
                    ? "Analyzing kinematics..."
                    : isRecording
                      ? "Recording gesture... 🔴"
                      : countdown !== null
                        ? "Get ready..."
                        : "🎥 Try Signing It"}
                </button>
              </div>
            </div>

            {/* Evaluation Result Feedback */}
            {evalResult && (
              <div
                className={`eval-card ${evalResult.passed ? "passed" : "failed"}`}
              >
                <div className="eval-card-header">
                  <h3>
                    {evalResult.passed
                      ? "🎉 Sign Mastered!"
                      : "⚠️ Sign Needs Adjustment"}
                  </h3>
                  <span style={{ fontWeight: 600, fontSize: "13px" }}>
                    Confidence: {(evalResult.confidence * 100).toFixed(1)}%
                  </span>
                </div>

                <p
                  style={{
                    margin: 0,
                    fontWeight: 600,
                    color: evalResult.passed ? "var(--green)" : "#87570e",
                  }}
                >
                  {evalResult.praise}
                </p>

                {evalResult.feedback && evalResult.feedback.length > 0 && (
                  <div style={{ marginTop: "4px" }}>
                    {!evalResult.passed && (
                      <div
                        style={{
                          fontSize: "12px",
                          fontWeight: "700",
                          textTransform: "uppercase",
                          letterSpacing: "0.06em",
                          color: "#a23e2a",
                          marginBottom: "8px",
                        }}
                      >
                        🔍 What was not correct:
                      </div>
                    )}
                    <ul className="eval-tips-list">
                      {evalResult.feedback.map((tip, idx) => (
                        <li key={idx} style={{ marginBottom: "6px" }}>
                          {tip}
                        </li>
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
                    <button
                      className="retry-sign-btn"
                      onClick={startPracticeAttempt}
                    >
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

export default LearningSpace;
