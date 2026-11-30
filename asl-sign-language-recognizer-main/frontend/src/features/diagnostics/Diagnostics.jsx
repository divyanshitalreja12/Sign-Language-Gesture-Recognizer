import { useState } from "react";
import { pct, title } from "../../shared/format";

export function Accuracy({ metrics }) {
  const benchmark = metrics?.landmark_benchmark;
  const dataset = metrics?.dataset;
  const total = dataset?.counts
    ? Object.values(dataset.counts).reduce(
        (sum, split) => sum + (split.usable || 0),
        0,
      )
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
          <p>
            {dataset?.training_eligible?.toLocaleString() ?? "—"} eligible
            training clips
          </p>
        </article>
      </div>
      <p className="accuracy-note">
        Adaptive CLAHE local-contrast enhancement and mid-shoulder coordinate
        scaling provide invariance against diverse camera angles, zoom, and poor
        illumination.
      </p>
    </section>
  );
}

export function Training({ metrics }) {
  const state = metrics?.training || metrics;
  const progress = state?.progress;
  const job = state?.job;
  const processed = Number(progress?.samples_processed || 0);
  const total = Number(
    progress?.training_samples || progress?.validation_samples || 0,
  );
  const progressPercent = total
    ? Math.min(100, Math.round((processed / total) * 100))
    : 0;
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
            <h3>
              {title(state?.experiment?.current_run) ||
                "MediaPipe Spatial-Temporal BiLSTM"}
            </h3>
          </div>
          <div
            className={`state-badge ${job?.state === "running" ? "" : "inactive"}`}
          >
            {job?.state === "running"
              ? "Running locally"
              : job?.state || "Active"}
          </div>
        </div>
        <div className="progress-copy">
          <span>
            {progress?.phase === "training"
              ? `Epoch ${progress.epoch} · processing clips`
              : progress?.phase || "Worker ready"}
          </span>
          <span>{progressPercent}%</span>
        </div>
        <div className="progress-track">
          <div
            className="progress-fill"
            style={{ width: `${progressPercent}%` }}
          />
        </div>
        <div className="run-stats">
          <div>
            <span>Epoch</span>
            <strong>
              {progress?.epoch
                ? `${progress.epoch} / ${progress.max_epochs}`
                : "Ready"}
            </strong>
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

export function Vocabulary({ classes }) {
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
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Try: book, drink, help…"
            />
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
      {!filtered.length && (
        <p className="no-results">No vocabulary matches “{query}”.</p>
      )}
    </section>
  );
}
