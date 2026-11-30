import confetti from "canvas-confetti";

export function triggerConfettiShower() {
  const duration = 3500;
  const end = Date.now() + duration;
  const colors = [
    "#1f6b4a",
    "#cbe86b",
    "#e0b034",
    "#4a90e2",
    "#f26457",
    "#2ecc71",
  ];

  const frame = () => {
    confetti({
      particleCount: 5,
      angle: 60,
      spread: 70,
      origin: { x: 0, y: 0.15 },
      colors,
      zIndex: 10000,
    });
    confetti({
      particleCount: 5,
      angle: 120,
      spread: 70,
      origin: { x: 1, y: 0.15 },
      colors,
      zIndex: 10000,
    });
    confetti({
      particleCount: 8,
      spread: 120,
      startVelocity: 25,
      origin: { x: 0.5, y: 0.05 },
      colors,
      zIndex: 10000,
    });

    if (Date.now() < end) {
      requestAnimationFrame(frame);
    }
  };
  frame();
}
