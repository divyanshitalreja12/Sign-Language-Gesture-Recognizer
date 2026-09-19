# Webcam Probe — Domain Shift Evaluation

This module evaluates the performance of the trained validation models on a small labeled webcam probe set containing several of the same glosses.

## Objective
Quantify the **WLASL $\rightarrow$ Webcam domain shift**:
- WLASL videos are dictionary-style, studio-lit frontal clips.
- Webcam clips introduce variations in lighting, background clutter, camera angle, resolution, and signer identity.

## Reported Metrics
- WLASL Test Top-1 & Top-5 (%)
- Webcam Probe Top-1 & Top-5 (%)
- Domain Gap (%) $= \text{WLASL Top-1} - \text{Webcam Top-1}$
