import { useCallback, useEffect, useRef, useState } from "react";
import AuthModal from "./features/accounts/AuthModal";
import LandingHero from "./features/accounts/LandingHero";
import CustomSignsStudio from "./features/custom-signs/CustomSignsStudio";
import {
  Accuracy,
  Training,
  Vocabulary,
} from "./features/diagnostics/Diagnostics";
import LearningSpace from "./features/learning/LearningSpace";
import SigningStudio from "./features/recognition/SigningStudio";
import { getJson } from "./shared/api";
import Header from "./shell/Header";

const APP_DATA_POLL_MS = 7000;

function App() {
  const [activeTab, setActiveTab] = useState("signing");
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState("login");
  const [guestEntered, setGuestEntered] = useState(false);
  const [token, setToken] = useState(localStorage.getItem("asl_token") || "");
  const activeToken = useRef(token);
  const [user, setUser] = useState({
    is_guest: true,
    username: "Guest",
    xp: 0,
  });
  const [userProgress, setUserProgress] = useState({
    mastered_count: 0,
    xp: 0,
    signs: {},
  });
  const [curriculum, setCurriculum] = useState(null);

  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [classes, setClasses] = useState([]);
  const [apiError, setApiError] = useState("");

  const isAuthenticated = Boolean(token && user && !user.is_guest);
  const isUnlocked = isAuthenticated || guestEntered;

  const fetchUserData = async (currentToken) => {
    if (!currentToken) return;
    try {
      const authHeaders = { Authorization: `Bearer ${currentToken}` };
      const [userRes, progRes] = await Promise.all([
        fetch("/api/v1/auth/me", { headers: authHeaders })
          .then((r) => (r.ok ? r.json() : null))
          .catch(() => null),
        fetch("/api/v1/learn/progress", { headers: authHeaders })
          .then((r) => (r.ok ? r.json() : null))
          .catch(() => null),
      ]);
      if (activeToken.current !== currentToken) return;
      if (userRes?.user) setUser(userRes.user);
      if (progRes) setUserProgress(progRes);
    } catch {
      // Ignore background auth error
    }
  };

  const refreshData = async () => {
    try {
      const [nextHealth, nextMetrics, vocabulary, currData] = await Promise.all(
        [
          getJson("/api/v1/health"),
          getJson("/api/v1/metrics"),
          getJson("/api/v1/classes"),
          getJson("/api/v1/learn/curriculum").catch(() => null),
        ],
      );
      setHealth(nextHealth);
      setMetrics(nextMetrics);
      setClasses(vocabulary.classes || []);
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
    }, APP_DATA_POLL_MS);
    return () => clearInterval(timer);
  }, [token]);

  const handleAuthSuccess = (newUser, newToken) => {
    activeToken.current = newToken;
    setUser(newUser);
    setToken(newToken);
    setGuestEntered(false);
    setActiveTab("signing");
  };

  const handleLogout = () => {
    activeToken.current = "";
    localStorage.removeItem("asl_token");
    setToken("");
    setGuestEntered(false);
    setUser({ is_guest: true, username: "Guest", xp: 0 });
    setUserProgress({ mastered_count: 0, xp: 0, signs: {} });
  };

  const updateCustomModel = useCallback((modelTrained, revision) => {
    setHealth(
      (previous) =>
        previous && {
          ...previous,
          custom_model_active: modelTrained,
          custom_model_revision: revision,
        },
    );
  }, []);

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
            <SigningStudio ready={ready} health={health} />
          </section>
        )}

        {/* Tab 3: Custom Sign Studio */}
        {activeTab === "custom" && (
          <section style={{ paddingTop: "20px" }}>
            <CustomSignsStudio
              onSignsUpdated={updateCustomModel}
              onOpenSigningStudio={() => setActiveTab("signing")}
            />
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
                  The system analyzes isolated sign gestures. Hand and
                  upper-body keypoints are normalized with CLAHE contrast
                  compensation and mid-shoulder centering to resist lighting
                  shifts and camera distance.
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
