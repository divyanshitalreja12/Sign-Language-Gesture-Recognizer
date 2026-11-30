function LandingHero({ onOpenAuth, onContinueGuest }) {
  return (
    <section
      className="hero"
      style={{
        textAlign: "center",
        maxWidth: "800px",
        margin: "70px auto 100px",
        padding: "40px 24px",
      }}
    >
      <div
        className="eyebrow"
        style={{ letterSpacing: "0.15em", color: "var(--green)" }}
      >
        AMERICAN SIGN LANGUAGE RECOGNITION & LEARNING
      </div>
      <h1 style={{ margin: "24px auto", fontSize: "clamp(46px, 7vw, 90px)" }}>
        See the sign.
        <br />
        <em>Find the word.</em>
      </h1>
      <p
        className="lede"
        style={{ margin: "0 auto 40px", maxWidth: "560px", color: "#59645e" }}
      >
        Learn 100+ American Sign Language words with real video demonstrations,
        receive instant kinematic AI feedback, and train your own custom signs.
      </p>
      <div
        style={{
          display: "flex",
          gap: "16px",
          justifyContent: "center",
          alignItems: "center",
          flexWrap: "wrap",
        }}
      >
        <button
          className="primary-button"
          style={{ fontSize: "15px", padding: "16px 32px", cursor: "pointer" }}
          onClick={() => onOpenAuth("register")}
        >
          Sign Up
        </button>
        <button
          className="upload-control"
          style={{
            fontSize: "15px",
            padding: "16px 32px",
            cursor: "pointer",
            background: "white",
          }}
          onClick={() => onOpenAuth("login")}
        >
          Log In
        </button>
      </div>
      <div style={{ marginTop: "24px" }}>
        <button
          className="text-control"
          style={{
            fontSize: "13px",
            color: "#69716d",
            textDecoration: "underline",
            cursor: "pointer",
          }}
          onClick={onContinueGuest}
        >
          Or explore as guest
        </button>
      </div>
    </section>
  );
}

export default LandingHero;
