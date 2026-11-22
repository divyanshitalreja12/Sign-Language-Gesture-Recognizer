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


// [Milestone 1/30: component logic refinement]
