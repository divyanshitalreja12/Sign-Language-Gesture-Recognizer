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
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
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
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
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
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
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
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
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
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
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
        <div className="flowchart-decision-pill">How did it feel?</div>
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
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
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
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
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

export default HowToLearnFlowchart;
