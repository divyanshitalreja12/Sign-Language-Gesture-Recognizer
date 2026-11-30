#!/usr/bin/env python3
"""Build the Polaris-branded OJT PRD PDF (same header logo / accent bar as the official template).

Scope: WLASL-100 CNN-LSTM (LRCN) product — React + FastAPI webcam demo, confidence rejection,
interactive Top-5, custom-sign enrollment, extensible num_classes (100→200/300 design),
accuracy + domain-shift / limitations report. Continuous SLR and WLASL-2000 train out of scope.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "OJT-PRD.pdf"
OUT_NAMED = ROOT / "docs" / "PRD_Sign_Language_Gesture_Recognizer.pdf"
LOGO = ROOT / "docs" / "assets" / "polaris-logo.png"

# Polaris template palette (sampled from official Google Docs export)
NAVY = colors.Color(26 / 255, 54 / 255, 93 / 255)
TABLE_HEAD = colors.Color(235 / 255, 248 / 255, 255 / 255)
TABLE_GRID = colors.Color(180 / 255, 198 / 255, 220 / 255)
ORANGE = colors.Color(245 / 255, 166 / 255, 35 / 255)
BODY = colors.Color(0.12, 0.12, 0.12)
MUTED = colors.Color(0.35, 0.38, 0.42)

MARGIN_L = 0.85 * inch
MARGIN_R = 0.85 * inch
MARGIN_T = 1.05 * inch
MARGIN_B = 0.7 * inch


def _register_fonts() -> tuple[str, str]:
    regular = "/System/Library/Fonts/Supplemental/Arial.ttf"
    bold = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    pdfmetrics.registerFont(TTFont("PRDBody", regular))
    pdfmetrics.registerFont(TTFont("PRDBold", bold))
    return "PRDBody", "PRDBold"


def _styles(body: str, bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}
    s["title"] = ParagraphStyle(
        "prd_title",
        parent=base["Title"],
        fontName=bold,
        fontSize=20,
        leading=24,
        textColor=NAVY,
        spaceAfter=4,
        alignment=TA_LEFT,
    )
    s["subtitle"] = ParagraphStyle(
        "prd_sub",
        parent=base["Normal"],
        fontName=bold,
        fontSize=14,
        leading=18,
        textColor=NAVY,
        spaceAfter=10,
    )
    s["course"] = ParagraphStyle(
        "prd_course",
        parent=base["Normal"],
        fontName=body,
        fontSize=10,
        leading=13,
        textColor=BODY,
        spaceAfter=12,
    )
    s["h1"] = ParagraphStyle(
        "prd_h1",
        parent=base["Heading1"],
        fontName=bold,
        fontSize=13,
        leading=16,
        textColor=NAVY,
        spaceBefore=14,
        spaceAfter=8,
    )
    s["h2"] = ParagraphStyle(
        "prd_h2",
        parent=base["Heading2"],
        fontName=bold,
        fontSize=11,
        leading=14,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    s["body"] = ParagraphStyle(
        "prd_body",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "prd_bullet",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        leftIndent=8,
        spaceAfter=2,
    )
    s["cell"] = ParagraphStyle(
        "prd_cell",
        parent=base["Normal"],
        fontName=body,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["cell_b"] = ParagraphStyle(
        "prd_cell_b",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["head_cell"] = ParagraphStyle(
        "prd_head_cell",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=NAVY,
    )
    s["note"] = ParagraphStyle(
        "prd_note",
        parent=base["Normal"],
        fontName=body,
        fontSize=8.5,
        leading=11,
        textColor=MUTED,
        spaceAfter=8,
    )
    s["footer"] = ParagraphStyle(
        "prd_footer",
        parent=base["Normal"],
        fontName=body,
        fontSize=8,
        textColor=MUTED,
        alignment=TA_CENTER,
    )
    return s


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    page_w, page_h = letter
    if LOGO.exists():
        logo_w = 1.35 * inch
        logo_h = logo_w * (552 / 2301)
        canvas.drawImage(
            str(LOGO),
            page_w - MARGIN_R - logo_w + 0.05 * inch,
            page_h - 0.72 * inch,
            width=logo_w,
            height=logo_h,
            mask="auto",
            preserveAspectRatio=True,
        )
    canvas.setStrokeColor(ORANGE)
    canvas.setFillColor(ORANGE)
    canvas.setLineWidth(1.6)
    y = page_h - 0.88 * inch
    canvas.line(MARGIN_L, y, page_w - MARGIN_R, y)
    canvas.setFont("PRDBody", 8)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(
        page_w / 2, 0.4 * inch, f"Polaris School of Technology · OJT PRD · Page {doc.page}"
    )
    canvas.restoreState()


def _table(data: list[list], col_widths: list[float], styles: dict) -> Table:
    wrapped: list[list] = []
    for r_i, row in enumerate(data):
        out_row = []
        for c_i, cell in enumerate(row):
            if isinstance(cell, Paragraph):
                out_row.append(cell)
            else:
                style = (
                    styles["head_cell"]
                    if r_i == 0
                    else (styles["cell_b"] if c_i == 0 else styles["cell"])
                )
                out_row.append(Paragraph(str(cell), style))
        wrapped.append(out_row)
    t = Table(wrapped, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEAD),
                ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.6, TABLE_GRID),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
            ]
        )
    )
    return t


def _bullets(items: list[str], styles: dict) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(i, styles["bullet"]), leftIndent=12, value="•") for i in items],
        bulletType="bullet",
        start="•",
        leftIndent=14,
        bulletFontName="PRDBody",
        bulletFontSize=9.5,
        spaceBefore=2,
        spaceAfter=6,
    )


class _ArchDiagram(Flowable):
    """Compact LRCN pipeline flowchart for Section 3.2."""

    def __init__(self, width: float = 6.6 * inch, height: float = 1.55 * inch):
        super().__init__()
        self.width = width
        self.height = height

    def draw(self) -> None:
        d = Drawing(self.width, self.height)
        labels = ["Webcam", "React UI", "FastAPI", "CNN", "LSTM", "Top-k"]
        y = 58
        bw, bh = 68, 34
        gap = 12
        start_x = 6
        xs = [start_x + i * (bw + gap) for i in range(len(labels))]
        for x, label in zip(xs, labels):
            d.add(
                Rect(
                    x, y, bw, bh, rx=4, ry=4, fillColor=TABLE_HEAD, strokeColor=NAVY, strokeWidth=1
                )
            )
            d.add(
                String(
                    x + bw / 2,
                    y + 13,
                    label,
                    fontName="PRDBold",
                    fontSize=8,
                    fillColor=NAVY,
                    textAnchor="middle",
                )
            )
        mid_y = y + bh / 2
        for i in range(len(xs) - 1):
            x0 = xs[i] + bw
            x1 = xs[i + 1]
            d.add(Line(x0 + 1, mid_y, x1 - 5, mid_y, strokeColor=ORANGE, strokeWidth=1.4))
            d.add(Line(x1 - 9, mid_y + 3.5, x1 - 3, mid_y, strokeColor=ORANGE, strokeWidth=1.4))
            d.add(Line(x1 - 9, mid_y - 3.5, x1 - 3, mid_y, strokeColor=ORANGE, strokeWidth=1.4))
        d.add(
            String(
                self.width / 2,
                18,
                "LRCN: 16 frames → MobileNetV2 → LSTM → softmax(num_classes); default 100, head swappable",
                fontName="PRDBody",
                fontSize=7.5,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
        d.drawOn(self.canv, 0, 0)


def build() -> Path:
    body, bold = _register_fonts()
    styles = _styles(body, bold)
    story: list = []

    story.append(Paragraph("Product Requirement Document (PRD)", styles["title"]))
    story.append(Paragraph("Sign Language Gesture Recognizer", styles["subtitle"]))
    story.append(
        Paragraph(
            "<b>Course / Track:</b> On-the-Job Training (OJT) Project Framework<br/>"
            "<b>Track section filled:</b> Common Core + <b>7.4 Track D - Multimodal AI</b><br/>"
            "<b>Document status:</b> PRD v1.1 for mentor review (product polish revisions)",
            styles["course"],
        )
    )
    story.append(
        Paragraph(
            "This PRD describes the <b>simple but product-ready</b> initial system: recognise isolated "
            "American Sign Language (ASL) words from short webcam / video clips using a CNN-LSTM (LRCN) "
            "model on <b>WLASL-100</b>, with confidence-based rejection, interactive Top-5 explanations, "
            "optional <b>custom-sign</b> enrollment, an extensible "
            "<font face='Courier'>num_classes</font> head (100 now; 200/300 later without redesign), and "
            "an honesty section on dataset → webcam domain shift. It does <b>not</b> promise continuous "
            "sentence-level translation, training WLASL-2000, or real-time closed captioning of fluent "
            "conversation.",
            styles["note"],
        )
    )

    # 1
    story.append(Paragraph("1. Document Overview &amp; Metadata", styles["h1"]))
    meta = [
        ["Field", "Description / Student Inputs"],
        ["Project Title", "Sign Language Gesture Recognizer"],
        ["Project Track", "Multimodal AI (Computer Vision / Video)"],
        ["Team Members &amp; IDs", "Divyanshi Vinod Talreja - 240410700035 (solo)"],
        ["Assigned Mentor", "Jayesh Golatkar"],
        ["Document Version &amp; Date", "v1.1 | 2 September 2026"],
        [
            "Primary deliverable",
            "Trained model + webcam demo + Top-5 UI + custom-sign add + accuracy / domain-shift report",
        ],
        ["Domain", "Accessibility Tech - word-level ASL recognition"],
        [
            "Grounding paper",
            "Donahue et al. Long-term Recurrent Convolutional Networks for Visual Recognition "
            "and Description. CVPR 2015. arXiv:1411.4389",
        ],
        [
            "Dataset",
            "WLASL (Word-Level American Sign Language) - WLASL-100 subset; signer-independent split",
        ],
    ]
    story.append(_table(meta, [2.1 * inch, 4.5 * inch], styles))

    # 2
    story.append(Paragraph("2. Executive Summary &amp; Problem Statement", styles["h1"]))
    story.append(Paragraph("2.1 Problem Statement", styles["h2"]))
    story.append(
        Paragraph(
            "Deaf and hard-of-hearing people, and the product teams that build for them, still lack "
            "lightweight tools that turn a short ASL gesture clip into a readable English gloss using only "
            "a laptop webcam. Many research demos stay as notebooks; commercial tools may need special "
            "sensors, closed models, or large vocabularies that are hard for a student OJT timeline to ship "
            "reliably.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "This project builds a <b>small, inspectable, usable</b> word-level recognizer: sample frames "
            "from a video, encode each frame with a CNN, model the sequence with an LSTM (LRCN, CVPR 2015), "
            "and return interactive Top-1 / Top-5 predictions <b>or</b> a clear rejection when confidence "
            "is too low. The classifier head is parameterized by "
            "<font face='Courier'>num_classes</font> so WLASL-100 is the graded default while WLASL-200/300 "
            "can be swapped later without redesign (2000 is not promised). Users can also enroll a "
            "<b>custom sign</b> with a few personal examples. The React + FastAPI app includes a Live Demo, "
            "Accuracy Report, and a <b>Model limitations / domain-shift</b> view that compares WLASL test "
            "accuracy with webcam (in-the-wild) performance.",
            styles["body"],
        )
    )

    story.append(Paragraph("2.2 Project Objectives", styles["h2"]))
    story.append(Paragraph("<b>Primary technical / functional goals</b>", styles["body"]))
    story.append(
        _bullets(
            [
                "Train a CNN-LSTM (LRCN) classifier on WLASL-100 using the official signer-independent split; "
                "keep <font face='Courier'>num_classes</font> configurable for a later WLASL-200/300 swap.",
                "Expose inference through FastAPI with confidence-based rejection and interactive Top-5 scores.",
                "Ship a React UI: login, live webcam demo (polished Top-5 bars), custom-sign enrollment, "
                "accuracy report, and metrics dashboard.",
                "Publish Top-1 / Top-5 vs VGG-GRU plus a short domain-shift comparison (WLASL test vs webcam).",
                "Cover API + core pipeline with unit/integration tests; document setup and architecture in README.",
            ],
            styles,
        )
    )
    story.append(Paragraph("<b>Key success metrics</b>", styles["body"]))
    metrics = [
        ["Metric", "Initial target"],
        ["Top-1 accuracy (WLASL-100 test)", "≥ 30% (beats / matches VGG-GRU baseline 25.97%)"],
        ["Top-5 accuracy (WLASL-100 test)", "≥ 55% (aligned with VGG-GRU Top-5 55.04%)"],
        ["Evaluation protocol", "Official WLASL signer-independent split (nslt_100.json)"],
        [
            "Confidence rejection",
            "If max softmax &lt; τ (default 0.40, tunable), return rejected=true — never force a gloss",
        ],
        [
            "Custom sign",
            "User records ≥3 clips of a new gloss; system adds class and supports predict on it (few-shot / light fine-tune)",
        ],
        [
            "Extensibility",
            "Changing num_classes 100→200/300 is a config + retrain, not an architecture rewrite",
        ],
        ["Inference latency", "&lt; 3 s per 2–4 s clip on CPU (16 sampled frames)"],
        ["Authentication", "Basic register/login with JWT; hashed passwords"],
        ["API test coverage", "pytest for /health, /predict, /metrics, /custom-signs (+ auth)"],
        ["UI", "Responsive React dashboard; interactive Top-5 confidence bars"],
        ["Final delivery", "Public live link + demo video by 25 November 2026"],
    ]
    story.append(_table(metrics, [2.2 * inch, 4.4 * inch], styles))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Target audience &amp; impact:</b> Deaf / hard-of-hearing users practising or demonstrating "
            "isolated ASL signs; accessibility product teams evaluating webcam-based recognition; OJT "
            "evaluators reviewing a measurable Multimodal AI build. Impact: a transparent, reproducible "
            "demo that shows what word-level ASL recognition can (and cannot) do with a student-scale stack.",
            styles["body"],
        )
    )

    # 3
    story.append(Paragraph("3. System Architecture &amp; High-Level Design", styles["h1"]))
    story.append(Paragraph("3.1 End-to-End System Pipeline", styles["h2"]))
    story.append(
        Paragraph(
            "<b>User flow:</b> User registers / logs in → opens Live Demo → records a short webcam clip "
            "(or uploads a video) → React posts the clip to FastAPI → backend samples 16 frames → "
            "CNN-LSTM inference → if max confidence ≥ τ show interactive Top-5 bars; else show "
            "<b>confidence rejection</b> (“I don’t recognise this sign with sufficient confidence”). "
            "Optional path: Custom Sign page → record ≥3 examples → add class / light fine-tune. "
            "Dashboard + Limitations pages read evaluation and webcam-probe metrics.",
            styles["body"],
        )
    )
    story.append(Paragraph("<b>Data ingestion</b>", styles["body"]))
    story.append(
        _bullets(
            [
                "Training: WLASL processed videos (Kaggle) + official JSON metadata / nslt_100.json splits.",
                "Runtime: browser webcam blob (.webm) or uploaded .mp4 via multipart HTTP.",
                "Mode: request/response (not a streaming caption bus).",
            ],
            styles,
        )
    )
    story.append(Paragraph("<b>Processing &amp; modeling engine</b>", styles["body"]))
    story.append(
        _bullets(
            [
                "OpenCV: decode video, uniformly sample 16 RGB frames, resize to 224×224, ImageNet normalize.",
                "Spatial CNN: pretrained MobileNetV2 (torchvision) → per-frame embedding (LRCN visual encoder).",
                "Temporal LSTM: 2-layer LSTM over the 16 embeddings → linear classifier over 100 glosses.",
                "Output: softmax probabilities; return Top-1 gloss and Top-5 list with scores.",
            ],
            styles,
        )
    )
    story.append(Paragraph("<b>Storage layer</b>", styles["body"]))
    story.append(
        Paragraph(
            "SQLite for users and optional prediction logs. Model weights on disk / Hugging Face Hub "
            "(<font face='Courier'>model_v1.pt</font>). Frozen <font face='Courier'>reports/metrics.json</font> "
            "for the dashboard (Top-1, Top-5, confusion summary). Webcam clips are processed in memory by "
            "default (not stored).",
            styles["body"],
        )
    )
    story.append(Paragraph("<b>Presentation layer</b>", styles["body"]))
    story.append(
        Paragraph(
            "React + Vite web app (Login, Live Demo, Accuracy Report, Dashboard). FastAPI REST under "
            "<font face='Courier'>/api/v1</font>. Charts via Recharts.",
            styles["body"],
        )
    )

    story.append(Paragraph("3.2 Architecture Diagram", styles["h2"]))
    story.append(_ArchDiagram())
    story.append(Spacer(1, 6))
    arch = [
        ["Layer", "Components"],
        [
            "Presentation",
            "React SPA (Vite) - Login · Webcam Demo · Accuracy Report · Dashboard (Recharts)",
        ],
        ["API", "FastAPI - Auth (JWT) · Predict · Metrics · Health"],
        [
            "Vision / sequence",
            "OpenCV → MobileNetV2 → LSTM → Linear(num_classes) → Top-5 + confidence gate (τ)",
        ],
        [
            "Data",
            "SQLite users + custom_signs · model_v1.pt · label_map.json · metrics.json · webcam_probe.json",
        ],
    ]
    story.append(_table(arch, [1.5 * inch, 5.1 * inch], styles))
    story.append(
        Paragraph(
            "Extensibility: the final Linear layer and <font face='Courier'>label_map.json</font> are "
            "driven by <font face='Courier'>num_classes</font> / a class list. Graded delivery trains "
            "WLASL-100; swapping to WLASL-200/300 later is config + retrain — not a new architecture. "
            "WLASL-2000 is out of scope. Offline path writes metrics; custom-sign path may lightly "
            "fine-tune or extend a prototype head without full retrain of 2000 classes.",
            styles["note"],
        )
    )

    # 4
    story.append(Paragraph("4. Technical Stack &amp; Infrastructure", styles["h1"]))
    story.append(
        Paragraph(
            "Assigned build stack for this project: <b>Python + PyTorch + OpenCV + React + FastAPI</b> "
            "(plus Tailwind CSS, Axios, torchvision). Continuous SLR libraries / CTC pipelines are out of "
            "core scope for this initial PRD.",
            styles["body"],
        )
    )
    stack = [
        ["Component", "Technologies / Frameworks chosen", "Rationale / justification"],
        [
            "Frontend / UI",
            "React 18, Vite, Tailwind CSS, Axios, Recharts, react-webcam",
            "Mandated React SPA; Tailwind for fast polish; Recharts for accuracy dashboard; Axios for API calls.",
        ],
        [
            "Backend API",
            "FastAPI (Python 3.11+), Uvicorn, Pydantic v2, SQLAlchemy + SQLite, JWT",
            "Same language as the ML stack; OpenAPI docs; simple auth without a heavy identity provider.",
        ],
        [
            "ML / AI",
            "PyTorch, torchvision (MobileNetV2), OpenCV, NumPy",
            "LRCN with parameterized num_classes head; MobileNetV2 keeps Colab/CPU feasible.",
        ],
        [
            "Database &amp; storage",
            "SQLite (users, custom_signs, optional clips); weights via Git LFS / Hugging Face Hub",
            "Store custom-sign metadata locally; keep large .pt files out of the main git history.",
        ],
        [
            "Deployment",
            "Train: Kaggle / Google Colab GPU; Frontend: Vercel; API: Render / Railway; Docker for API",
            "Free-tier friendly student deploy; CPU inference with 16-frame subsample.",
        ],
    ]
    story.append(_table(stack, [1.35 * inch, 2.35 * inch, 2.9 * inch], styles))

    # 5
    story.append(PageBreak())
    story.append(Paragraph("5. Functional &amp; Non-Functional Requirements", styles["h1"]))
    story.append(Paragraph("5.1 Functional Requirements", styles["h2"]))

    story.append(
        Paragraph(
            "<b>Feature 1 - Core module (webcam demo + confidence rejection + interactive Top-5)</b>",
            styles["body"],
        )
    )
    f1 = [
        ["Aspect", "Detail"],
        ["Users", "Registered demo user (student / accessibility reviewer)"],
        [
            "Input",
            "2–4 s webcam recording or short uploaded ASL video of one isolated sign; torso and hands "
            "visible preferred.",
        ],
        [
            "Behaviour",
            "<b>Confidence gate (prominent):</b> compute max softmax p*. If p* &lt; τ (default 0.40), "
            "UI shows: “I don’t recognise this sign with sufficient confidence. Try again.” — "
            "<b>no forced Top-1 gloss</b>. If accepted, show Top-1 plus an interactive Top-5 panel "
            "(e.g. HELLO 62% | THANK-YOU 18% | …) with horizontal confidence bars so uncertainty is "
            "visible. τ is configurable in config / health.",
        ],
        [
            "Output",
            "Accepted: Top-1 + polished Top-5 bars. Rejected: rejection banner + still show Top-5 as "
            "“closest guesses” for teaching. Accuracy Report + Limitations pages for metrics.",
        ],
    ]
    story.append(_table(f1, [1.3 * inch, 5.3 * inch], styles))
    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            "<b>Feature 2 - Custom sign enrollment (product differentiator)</b>", styles["body"]
        )
    )
    f_custom = [
        ["Aspect", "Detail"],
        ["Goal", "Feel like a usable product, not only a fixed 100-class demo"],
        [
            "Input",
            "User-chosen gloss name + ≥3 short webcam clips of that sign (same person / similar framing).",
        ],
        [
            "Behaviour",
            "Store clips + label in SQLite; run a <b>lightweight</b> update: either (a) freeze CNN+LSTM "
            "backbone and train / expand only the classifier head for the new class, or (b) few-shot "
            "prototype (mean embedding) for the custom gloss. Prefer (a) when GPU/time allows; (b) as "
            "CPU fallback. New class appears in /classes and can be predicted like WLASL glosses.",
        ],
        [
            "Limits",
            "v1 supports a small number of personal custom signs per user (e.g. ≤10). Not a full "
            "retrain of WLASL-2000. Custom quality depends on clip consistency.",
        ],
    ]
    story.append(_table(f_custom, [1.3 * inch, 5.3 * inch], styles))
    story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Feature 3 - API layer (REST)</b>", styles["body"]))
    story.append(
        Paragraph(
            "Prefix <font face='Courier'>/api/v1</font>. JSON + multipart video. Auth header: "
            "<font face='Courier'>Authorization: Bearer &lt;JWT&gt;</font>.",
            styles["body"],
        )
    )
    api = [
        ["Method", "Path", "Purpose"],
        ["POST", "/auth/register", "Create demo user (email + password)"],
        ["POST", "/auth/login", "Credentials → JWT access token"],
        ["GET", "/auth/me", "Current user profile"],
        ["POST", "/predict", "Video → Top-5 + rejected flag + threshold τ"],
        ["POST", "/custom-signs", "Create custom gloss + upload ≥3 example clips"],
        ["GET", "/custom-signs", "List current user’s custom signs"],
        ["POST", "/custom-signs/{id}/finetune", "Trigger light head update / prototype build"],
        ["GET", "/metrics", "WLASL eval metrics for dashboard"],
        ["GET", "/metrics/webcam-probe", "Optional webcam / domain-shift summary"],
        ["GET", "/health", "Model loaded, num_classes, τ, version"],
        ["GET", "/classes", "Active gloss list (WLASL-100 + custom)"],
    ]
    story.append(_table(api, [1.15 * inch, 2.25 * inch, 3.2 * inch], styles))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Predict response shape: <font face='Courier'>{ rejected, threshold, top1, "
            "top5: [{gloss, score}], latency_ms }</font>. When "
            "<font face='Courier'>rejected=true</font>, UI must not present top1 as a firm answer.",
            styles["body"],
        )
    )

    story.append(
        Paragraph("<b>Feature 4 - Model inferencing &amp; extensible head</b>", styles["body"])
    )
    story.append(
        _bullets(
            [
                "<b>Realtime (demo):</b> one HTTP request per clip; 16-frame CNN-LSTM on CPU; apply τ gate.",
                "<b>Extensible head:</b> <font face='Courier'>CNNLSTM(num_classes=N)</font> + "
                "<font face='Courier'>label_map.json</font>. Default N=100. Design allows N=200/300 "
                "retrain later; N=2000 not promised.",
                "<b>Offline batch:</b> Colab/Kaggle train/eval → metrics.json (+ optional webcam_probe.json).",
                "<b>No continuous decoding in v1:</b> each clip is one isolated sign (word-level).",
            ],
            styles,
        )
    )

    story.append(
        Paragraph("<b>Feature 5 - Dashboard, limitations &amp; polish</b>", styles["body"])
    )
    story.append(
        _bullets(
            [
                "Interactive Top-5 confidence bars on the Live Demo (primary XAI).",
                "Dashboard charts: Top-1 vs Top-5; optional confused-gloss pairs; reject rate if logged.",
                "<b>Model limitations / dataset bias</b> page: WLASL test Top-1/Top-5 vs a small labeled "
                "webcam probe set (same glosses); short narrative on domain shift (lighting, signer, "
                "background) — turns Risk #webcam into an academic deliverable.",
                "Basic auth / session gate; README with setup, architecture diagram, reproduction steps.",
            ],
            styles,
        )
    )

    story.append(Paragraph("5.2 Non-Functional Requirements", styles["h2"]))
    story.append(
        _bullets(
            [
                "<b>Performance &amp; latency:</b> prediction target &lt; 3 s per clip on CPU with 16 frames. "
                "(A 200 ms SLA is not claimed - unrealistic for full CNN-LSTM on student hosts.)",
                "<b>Scalability &amp; concurrency:</b> sized for demo / viva traffic (few simultaneous users). "
                "Not a production high-QPS accessibility SaaS.",
                "<b>Security &amp; privacy:</b> hashed passwords; JWT expiry; HTTPS on deploy; webcam clips "
                "not persisted by default; public WLASL used for training only.",
                "<b>Reliability &amp; availability:</b> if weights fail to load, /health reports error and "
                "/predict returns 503; graceful UI errors for camera denial; confidence rejection preferred "
                "over a wrong forced gloss.",
            ],
            styles,
        )
    )

    # 6
    story.append(Paragraph("6. Data Strategy &amp; Management", styles["h1"]))
    story.append(
        _bullets(
            [
                "<b>Dataset source &amp; acquisition:</b> WLASL (Li et al., WACV 2020) - graded training on "
                "<b>WLASL-100</b> (~2,038 clips). Kaggle processed videos + "
                "<font face='Courier'>nslt_100.json</font>. Data loaders accept a "
                "<font face='Courier'>subset_size ∈ {100, 200, 300}</font> config for later experiments "
                "without promising a 2000-class train.",
                "<b>Custom-sign data:</b> user-recorded clips stored under the authenticated user’s "
                "SQLite records (local / server disk, not public).",
                "<b>Webcam probe set (domain shift):</b> small self-collected labeled clips (e.g. 5–10 "
                "glosses × a few takes) used only for the Limitations report — not mixed into WLASL train.",
                "<b>Preprocessing &amp; cleaning:</b> drop missing IDs; 16 frames; 224×224; ImageNet mean/std; "
                "train-time crop/flip only.",
                "<b>Data privacy &amp; compliance:</b> respect WLASL C-UDA / source terms; predict clips "
                "in-memory by default; custom-sign clips deletable by the user.",
                "<b>Data version control:</b> GitHub from 6 Sept; document dataset revision + model checksum; "
                "weights via LFS/Hub — do not commit raw WLASL videos.",
            ],
            styles,
        )
    )

    # 7
    story.append(Paragraph("7. Track-Specific Requirements", styles["h1"]))
    story.append(
        Paragraph(
            "Tracks A–C are <b>not</b> filled. This project completes <b>7.4 Track D: Multimodal AI</b> only.",
            styles["body"],
        )
    )
    story.append(Paragraph("7.4 Track D: Multimodal AI", styles["h2"]))
    story.append(Paragraph("<b>Multimodal data fusion</b>", styles["body"]))
    story.append(
        Paragraph(
            "ASL recognition is inherently <b>spatio-temporal</b>: each frame is a visual (spatial) modality "
            "and the ordered sequence carries motion (temporal) modality. Fusion for v1 follows classic "
            "<b>LRCN sequential / late fusion</b>: a CNN encodes each frame independently; an LSTM fuses "
            "the time stream into one classification. We do not train a vision-language transformer or "
            "pose+RGB dual-stream network for the initial PRD (higher risk / compute).",
            styles["body"],
        )
    )
    fusion = [
        ["Stream", "Modality", "Role"],
        ["A - spatial", "RGB frame (MobileNetV2)", "Appearance: hand shape, pose, body context"],
        [
            "B - temporal",
            "Sequence of frame embeddings (LSTM)",
            "Motion: how the sign unfolds over time",
        ],
    ]
    story.append(_table(fusion, [1.5 * inch, 2.5 * inch, 2.6 * inch], styles))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Model architecture</b>", styles["body"]))
    story.append(
        Paragraph(
            "LRCN instantiation: Time-distributed MobileNetV2 (ImageNet-pretrained; freeze early layers, "
            "optionally fine-tune last block) → 2-layer LSTM (hidden 256) → dropout → "
            "<font face='Courier'>nn.Linear(hidden, num_classes)</font>. "
            "<b>num_classes defaults to 100</b> for graded WLASL-100 delivery; the same module accepts "
            "200/300 when a larger subset JSON is selected later. Loss: cross-entropy. Inference applies "
            "softmax + threshold τ for rejection. Custom signs extend the label map and either expand the "
            "Linear head or attach a prototype classifier — without redesigning the CNN-LSTM backbone. "
            "Mirrors Donahue et al. (CVPR 2015) adapted to word-level ASL.",
            styles["body"],
        )
    )
    story.append(Paragraph("<b>Domain references</b>", styles["body"]))
    story.append(
        _bullets(
            [
                "Donahue et al. <i>Long-term Recurrent Convolutional Networks for Visual Recognition and "
                "Description.</i> CVPR 2015 (arXiv:1411.4389).",
                "Li et al. <i>Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset "
                "and Methods Comparison.</i> WACV 2020 (WLASL). Literature baselines on WLASL-100: "
                "VGG-GRU Top-1 25.97% / Top-5 55.04%; I3D Top-1 65.89% (context upper bound, not our model).",
            ],
            styles,
        )
    )
    story.append(Paragraph("<b>Explainable AI (XAI) &amp; latency</b>", styles["body"]))
    story.append(
        _bullets(
            [
                "<b>Interactive Top-5 bars</b> on every prediction (primary XAI) — user sees why the "
                "model is uncertain (e.g. HELLO 62% vs THANK-YOU 18%).",
                "<b>Confidence rejection</b> as an explicit UX state, not a silent wrong label.",
                "Month 3: Grad-CAM on one sampled frame for the demo video / report.",
                "Latency: 16-frame subsample; MobileNetV2; CPU inference; optional ONNX later.",
            ],
            styles,
        )
    )

    # 8
    story.append(Paragraph("8. Testing, QA &amp; Validation Strategy", styles["h1"]))
    story.append(
        _bullets(
            [
                "<b>Unit &amp; integration testing:</b> pytest + httpx for /health, /predict "
                "(accepted + rejected paths), /metrics, /custom-signs, auth. Unit tests for frame sampler, "
                "top-k helper, and threshold gate. CI may use a tiny random-weight stub.",
                "<b>Model validation &amp; benchmarks:</b> official WLASL-100 test (signer-independent) "
                "Top-1/Top-5 vs VGG-GRU. Separate webcam-probe accuracy for the Limitations page. Do not "
                "claim I3D parity.",
                "<b>Edge case handling:</b> empty / too-short clip, unsupported mime, camera denied, "
                "unauthenticated predict, custom sign with &lt;3 clips → clear errors; model missing → 503; "
                "low confidence → rejected=true.",
            ],
            styles,
        )
    )

    # 9
    story.append(Paragraph("9. Deployment &amp; CI/CD Strategy", styles["h1"]))
    story.append(
        _bullets(
            [
                "<b>Version control:</b> GitHub from 6 September - <font face='Courier'>main</font> "
                "(demo-stable), <font face='Courier'>development</font>, short "
                "<font face='Courier'>feature/*</font> branches. Tag a release before each viva.",
                "<b>Containerization:</b> Dockerfile for the FastAPI + model runtime; frontend as a Vite "
                "production build on Vercel (or Nginx).",
                "<b>CI/CD &amp; live link:</b> GitHub Actions runs pytest on PR. Public live URL required "
                "by 25 November. Demo video: accepted Top-5 path + confidence rejection + custom-sign "
                "add + Limitations page + one media-error case.",
            ],
            styles,
        )
    )

    # 10
    story.append(Paragraph("10. Project Milestones &amp; Evaluation Roadmap", styles["h1"]))
    miles = [
        ["Phase / evaluation", "Milestones &amp; deliverables", "Deadline"],
        [
            "PRD approval",
            "This initial PRD submitted, reviewed, revised if asked",
            "30 Aug - 3 Sept 2026",
        ],
        [
            "GitHub base setup",
            "Repo, README stub, folders (frontend/, backend/, ml/, docs/), FastAPI hello + React shell",
            "6 September 2026",
        ],
        [
            "Viva 1 (Month 1)",
            "WLASL-100 download/explore; frame pipeline; overfit CNN-LSTM on 5 glosses; API contract stubs",
            "15-22 September 2026",
        ],
        [
            "Viva 2 (Month 2)",
            "Full WLASL-100 train/eval; /predict with τ rejection + Top-5 UI; first dashboard charts; "
            "num_classes config documented",
            "15-22 October 2026",
        ],
        [
            "Viva 3 (Month 3)",
            "Custom-sign enrollment; Limitations / domain-shift page; auth; tests; Grad-CAM; Docker; deploy",
            "15-22 November 2026",
        ],
        [
            "Final deliverables",
            "Public live link + demo video (accept / reject / custom / limitations)",
            "25 November 2026",
        ],
        ["External final viva", "Defence, code review, live demo", "15-22 December 2026"],
    ]
    story.append(_table(miles, [1.55 * inch, 3.35 * inch, 1.7 * inch], styles))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>Explicitly out of scope for this initial PRD</b> (may be private stretch later - not "
            "promised to the evaluator here):",
            styles["body"],
        )
    )
    story.append(
        _bullets(
            [
                "Continuous / sentence-level sign language recognition (CTC, alignment, language model)",
                "Training WLASL-2000 (or promising SOTA on 2000 classes). Architecture is only "
                "<i>ready</i> for a later 200/300 subset experiment — not a graded 2000 deliverable",
                "I3D / transformer SOTA chasing for the graded demo",
                "Native mobile apps; production accessibility SaaS multi-tenancy",
                "Real-time 30 FPS streaming captions of fluent conversation",
            ],
            styles,
        )
    )

    # 11
    story.append(Paragraph("11. Risk Management &amp; Constraints", styles["h1"]))
    risks = [
        ["Identified risk", "Impact / severity", "Mitigation strategy"],
        [
            "Compute / GPU limits",
            "High",
            "Freeze CNN early layers; 16 frames; MobileNetV2; train on Kaggle/Colab free GPU",
        ],
        [
            "Broken original WLASL download links",
            "High",
            "Use Kaggle processed WLASL video dump + official JSON splits",
        ],
        [
            "Low Top-1 on signer-independent test",
            "High",
            "Stay on WLASL-100; report Top-5; compare fairly to VGG-GRU, not I3D",
        ],
        [
            "Webcam domain shift vs dataset videos",
            "High (academic)",
            "Measure it: Limitations page (WLASL test vs webcam probe); τ rejection; UI framing tips; "
            "light augmentation",
        ],
        [
            "Custom-sign overfitting / poor few-shot quality",
            "Medium",
            "Require ≥3 clips; freeze backbone; limit custom classes; show low-confidence rejection",
        ],
        [
            "API / cloud cost",
            "Medium",
            "SQLite locally; free-tier Vercel + Render/Railway; no paid inference API",
        ],
        [
            "Scope creep (continuous SLR)",
            "High",
            "Freeze this PRD as v1; continuous recognition stays stretch after Viva 2 only",
        ],
    ]
    story.append(_table(risks, [2.1 * inch, 1.3 * inch, 3.2 * inch], styles))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "<b>Appendix A - Model limitations &amp; dataset bias (graded narrative)</b>",
            styles["h2"],
        )
    )
    story.append(
        Paragraph(
            "The Accuracy Report will include a short academic honesty section, not only leaderboard "
            "numbers. WLASL clips are mostly frontal dictionary-style videos; a laptop webcam differs in "
            "lighting, background clutter, camera angle, and signer identity. We will:",
            styles["body"],
        )
    )
    story.append(
        _bullets(
            [
                "Report official WLASL-100 test Top-1 / Top-5 (signer-independent).",
                "Collect a small labeled <b>webcam probe</b> (subset of the same glosses) and report "
                "probe Top-1 / Top-5 separately.",
                "Discuss the gap as <b>domain shift</b> (not “the model is broken”), and show how "
                "confidence rejection + Top-5 alternatives mitigate wrong forced answers in the wild.",
                "Note dataset bias risks: gloss frequency imbalance, limited signer diversity relative "
                "to real users, and English-gloss labels that may not cover a user’s personal vocabulary "
                "(addressed partly by Custom Sign).",
            ],
            styles,
        )
    )

    story.append(Paragraph("<b>Appendix B - Solo ownership</b>", styles["h2"]))
    roles = [
        ["Role", "Responsibility"],
        [
            "Student (solo)",
            "Divyanshi Vinod Talreja (240410700035) - end-to-end: data, model, API, UI, docs, demo",
        ],
        ["Mentor", "Jayesh Golatkar - review, guidance, viva feedback"],
    ]
    story.append(_table(roles, [1.5 * inch, 5.1 * inch], styles))
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "End of PRD v1.1 - Sign Language Gesture Recognizer (Multimodal AI) · "
            "Polaris School of Technology OJT.",
            styles["note"],
        )
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Sign Language Gesture Recognizer - OJT PRD v1.1",
        author="Divyanshi Vinod Talreja",
        subject="Polaris School of Technology - OJT Product Requirement Document",
    )
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    shutil.copy2(OUT, OUT_NAMED)
    return OUT_NAMED


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
    print(f"Also wrote {OUT}")
