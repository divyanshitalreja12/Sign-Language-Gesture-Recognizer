import { useEffect, useMemo, useRef, useState } from "react";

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
            style={{ padding: "10px 18px", fontSize: "13px" }}
            onClick={() => onOpenAuth("register")}
          >
            Sign Up <span>→</span>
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


// [Milestone 2/30: component logic refinement]
