function Header({
  ready,
  modelStatus,
  customModelActive,
  activeTab,
  onTabChange,
  isUnlocked,
  user,
  onOpenAuth,
  onLogout,
  progress,
}) {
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
      <a
        className="brand"
        href="#top"
        onClick={(e) => {
          e.preventDefault();
          onTabChange("signing");
        }}
      >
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
            <button className="logout-btn" onClick={onLogout}>
              Log out
            </button>
          </div>
        ) : (
          <div className="user-profile-badge">
            <span>👤 Guest Mode</span>
            <button
              className="login-btn-top"
              onClick={() => onOpenAuth("register")}
            >
              Save Account
            </button>
            <button className="logout-btn" onClick={onLogout}>
              Exit
            </button>
          </div>
        )}

        <div className={`live-pill ${ready ? "" : "inactive"}`}>
          <span className="pulse" />
          {ready
            ? customModelActive
              ? "Custom Ready"
              : modelStatus === "provisional_validation"
                ? "Preview ready"
                : "Ready"
            : "Training"}
        </div>
      </div>
    </header>
  );
}

export default Header;
