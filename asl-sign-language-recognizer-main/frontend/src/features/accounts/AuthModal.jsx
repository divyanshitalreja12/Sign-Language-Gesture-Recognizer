import { useEffect, useState } from "react";

function AuthModal({
  isOpen,
  onClose,
  onAuthSuccess,
  initialMode = "login",
  onContinueGuest,
}) {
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
      const endpoint = isRegister
        ? "/api/v1/auth/register"
        : "/api/v1/auth/login";
      const payload = isRegister
        ? { username, email, password }
        : { username_or_email: username, password };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }).catch(() => {
        throw new Error(
          "Could not reach SignScope. Check your connection and try again.",
        );
      });
      const data = await res.json().catch(() => null);
      if (res.status >= 500 || !data) {
        throw new Error(
          "The account service is temporarily unavailable. Try again in a moment.",
        );
      }
      if (!res.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Check your account details and try again.",
        );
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
        <button className="modal-close" onClick={onClose}>
          ✕
        </button>
        <h2>{isRegister ? "Create Account" : "Sign In"}</h2>
        <p>
          Save your sign language learning streak, mastered vocabulary, and
          custom signs.
        </p>

        <div className="auth-tabs">
          <button
            type="button"
            className={`auth-tab ${!isRegister ? "active" : ""}`}
            onClick={() => {
              setIsRegister(false);
              setError("");
            }}
          >
            Log In
          </button>
          <button
            type="button"
            className={`auth-tab ${isRegister ? "active" : ""}`}
            onClick={() => {
              setIsRegister(true);
              setError("");
            }}
          >
            Sign Up
          </button>
        </div>

        {error && (
          <div
            className="api-alert"
            role="alert"
            style={{ margin: "0 0 16px" }}
          >
            {error}
          </div>
        )}

        <form className="auth-form" onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="auth-username">
              {isRegister ? "Username" : "Username or Email"}
            </label>
            <input
              id="auth-username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="e.g. alex"
            />
          </div>

          {isRegister && (
            <div className="form-group">
              <label htmlFor="auth-email">Email Address</label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
              />
            </div>
          )}

          <div className="form-group">
            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              type="password"
              autoComplete={isRegister ? "new-password" : "current-password"}
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
            />
          </div>

          <button type="submit" className="auth-submit" disabled={loading}>
            {loading
              ? "Processing..."
              : isRegister
                ? "Create Account"
                : "Log In"}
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

export default AuthModal;
