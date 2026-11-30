#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Polaris-branded Architecture Design PDF for Sign Language Gesture Recognizer.

Covers high-level architecture, architecture patterns, entities, and ER diagram.
Aligned with PRD v1.1 (WLASL-100 CNN-LSTM, JWT, custom signs, confidence gate).
"""

from __future__ import annotations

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
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Architecture-Design.pdf"
LOGO = ROOT / "docs" / "assets" / "polaris-logo.png"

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
        "arch_title",
        parent=base["Title"],
        fontName=bold,
        fontSize=20,
        leading=24,
        textColor=NAVY,
        spaceAfter=4,
        alignment=TA_LEFT,
    )
    s["subtitle"] = ParagraphStyle(
        "arch_sub",
        parent=base["Normal"],
        fontName=bold,
        fontSize=14,
        leading=18,
        textColor=NAVY,
        spaceAfter=10,
    )
    s["course"] = ParagraphStyle(
        "arch_course",
        parent=base["Normal"],
        fontName=body,
        fontSize=10,
        leading=13,
        textColor=BODY,
        spaceAfter=12,
    )
    s["h1"] = ParagraphStyle(
        "arch_h1",
        parent=base["Heading1"],
        fontName=bold,
        fontSize=13,
        leading=16,
        textColor=NAVY,
        spaceBefore=14,
        spaceAfter=8,
    )
    s["h2"] = ParagraphStyle(
        "arch_h2",
        parent=base["Heading2"],
        fontName=bold,
        fontSize=11,
        leading=14,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    s["body"] = ParagraphStyle(
        "arch_body",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "arch_bullet",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        leftIndent=8,
        spaceAfter=2,
    )
    s["cell"] = ParagraphStyle(
        "arch_cell",
        parent=base["Normal"],
        fontName=body,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["cell_b"] = ParagraphStyle(
        "arch_cell_b",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["head_cell"] = ParagraphStyle(
        "arch_head_cell",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=NAVY,
    )
    s["note"] = ParagraphStyle(
        "arch_note",
        parent=base["Normal"],
        fontName=body,
        fontSize=8.5,
        leading=11,
        textColor=MUTED,
        spaceAfter=8,
    )
    s["footer"] = ParagraphStyle(
        "arch_footer",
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
        page_w / 2,
        0.4 * inch,
        f"Polaris School of Technology - Architecture Design - Page {doc.page}",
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
        [ListItem(Paragraph(i, styles["bullet"]), leftIndent=12, value="-") for i in items],
        bulletType="bullet",
        start="-",
        leftIndent=14,
        bulletFontName="PRDBody",
        bulletFontSize=9.5,
        spaceBefore=2,
        spaceAfter=6,
    )


def _box_label(
    d: Drawing, x: float, y: float, w: float, h: float, title: str, lines: list[str]
) -> None:
    d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=colors.white, strokeColor=NAVY, strokeWidth=1))
    d.add(
        Rect(
            x, y + h - 16, w, 16, rx=3, ry=3, fillColor=TABLE_HEAD, strokeColor=NAVY, strokeWidth=1
        )
    )
    d.add(Rect(x, y + h - 16, w, 5, fillColor=TABLE_HEAD, strokeColor=TABLE_HEAD, strokeWidth=0))
    d.add(
        String(
            x + w / 2,
            y + h - 12,
            title,
            fontName="PRDBold",
            fontSize=7.5,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    for i, line in enumerate(lines):
        d.add(
            String(
                x + 6,
                y + h - 28 - i * 10,
                line,
                fontName="PRDBody",
                fontSize=6.5,
                fillColor=BODY,
                textAnchor="start",
            )
        )


class _SystemDiagram(Flowable):
    """Full HLD: React pages, JWT, FastAPI, ML path, custom-sign path, SQLite+disk, offline train."""

    def __init__(self, width: float = 6.6 * inch, height: float = 4.55 * inch):
        super().__init__()
        self.width = width
        self.height = height

    def draw(self) -> None:
        d = Drawing(self.width, self.height)
        _box_label(
            d,
            8,
            286,
            458,
            46,
            "React SPA",
            [
                "Register/Login (JWT)  |  Live Demo  |  Custom Signs  |  Dashboard  |  Accuracy / Limits"
            ],
        )
        d.add(Line(237, 286, 237, 274, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(
            String(
                248,
                276,
                "REST + JWT Bearer",
                fontName="PRDBold",
                fontSize=6.5,
                fillColor=NAVY,
                textAnchor="start",
            )
        )
        _box_label(
            d,
            8,
            220,
            458,
            48,
            "FastAPI  /api/v1",
            ["Auth  |  Predict  |  Custom Signs  |  Metrics  |  Health  |  Classes"],
        )
        d.add(Line(118, 220, 118, 208, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(Line(348, 220, 348, 208, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(
            String(
                76,
                210,
                "Predict path",
                fontName="PRDBody",
                fontSize=6,
                fillColor=MUTED,
                textAnchor="start",
            )
        )
        d.add(
            String(
                312,
                210,
                "Custom-sign path",
                fontName="PRDBody",
                fontSize=6,
                fillColor=MUTED,
                textAnchor="start",
            )
        )
        _box_label(
            d,
            8,
            96,
            226,
            108,
            "ML Inference (shared backbone)",
            [
                "OpenCV -> 16 frames -> MobileNetV2",
                "-> LSTM embedding",
                "-> Linear(num_classes=100) softmax",
                "-> tau gate -> Top-1/Top-5 or reject",
            ],
        )
        _box_label(
            d,
            246,
            96,
            220,
            108,
            "Custom Sign Module (per user)",
            [
                ">=3 clips on disk; rows in SQLite",
                "PRIMARY: user-scoped prototypes",
                "(mean embedding; not global head)",
                "Optional: local-only head expand",
            ],
        )
        _box_label(
            d,
            8,
            40,
            226,
            48,
            "SQLite metadata",
            ["users, custom_signs, clip_metadata, logs"],
        )
        _box_label(
            d,
            246,
            40,
            220,
            48,
            "Local / server disk",
            ["custom clip .webm/.mp4 files only"],
        )
        _box_label(
            d,
            8,
            4,
            458,
            30,
            "Offline (never on live request): WLASL-100 + nslt_100.json -> train CNN-LSTM -> model_v1.pt + metrics.json + webcam_probe.json",
            [],
        )
        d.drawOn(self.canv, 0, 0)


class _ERDiagram(Flowable):
    """Crow's-foot-style ER: User - CustomSign - CustomSignClip; User - PredictionLog."""

    def __init__(self, width: float = 6.6 * inch, height: float = 3.05 * inch):
        super().__init__()
        self.width = width
        self.height = height

    def _box(
        self, d: Drawing, x: float, y: float, w: float, h: float, title: str, lines: list[str]
    ) -> None:
        d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=colors.white, strokeColor=NAVY, strokeWidth=1))
        d.add(
            Rect(
                x,
                y + h - 18,
                w,
                18,
                rx=3,
                ry=3,
                fillColor=TABLE_HEAD,
                strokeColor=NAVY,
                strokeWidth=1,
            )
        )
        d.add(
            Rect(x, y + h - 18, w, 6, fillColor=TABLE_HEAD, strokeColor=TABLE_HEAD, strokeWidth=0)
        )
        d.add(
            String(
                x + w / 2,
                y + h - 13,
                title,
                fontName="PRDBold",
                fontSize=8,
                fillColor=NAVY,
                textAnchor="middle",
            )
        )
        for i, line in enumerate(lines):
            d.add(
                String(
                    x + 8,
                    y + h - 34 - i * 12,
                    line,
                    fontName="PRDBody",
                    fontSize=7,
                    fillColor=BODY,
                    textAnchor="start",
                )
            )

    def draw(self) -> None:
        d = Drawing(self.width, self.height)
        # User (left)
        self._box(
            d,
            8,
            70,
            140,
            130,
            "User",
            ["id  PK", "email  UNIQUE", "password_hash", "created_at"],
        )
        # CustomSign (center)
        self._box(
            d,
            188,
            70,
            150,
            130,
            "CustomSign",
            ["id  PK", "user_id  FK", "gloss", "status", "created_at"],
        )
        # CustomSignClip (right)
        self._box(
            d,
            378,
            70,
            150,
            130,
            "CustomSignClip",
            ["id  PK", "custom_sign_id  FK", "path", "duration_ms"],
        )
        # PredictionLog (bottom under User)
        self._box(
            d,
            8,
            8,
            170,
            50,
            "PredictionLog",
            ["id PK | user_id FK | top1 | p_max | rejected | latency_ms"],
        )

        # User -> CustomSign
        d.add(Line(148, 135, 188, 135, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(
            String(
                168,
                140,
                "1 -- N",
                fontName="PRDBold",
                fontSize=6.5,
                fillColor=NAVY,
                textAnchor="middle",
            )
        )
        d.add(
            String(
                168,
                122,
                "owns",
                fontName="PRDBody",
                fontSize=6.5,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
        # CustomSign -> CustomSignClip
        d.add(Line(338, 135, 378, 135, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(
            String(
                358,
                140,
                "1 -- N",
                fontName="PRDBold",
                fontSize=6.5,
                fillColor=NAVY,
                textAnchor="middle",
            )
        )
        d.add(
            String(
                358,
                122,
                "has",
                fontName="PRDBody",
                fontSize=6.5,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
        # User -> PredictionLog (vertical)
        d.add(Line(78, 70, 78, 58, strokeColor=ORANGE, strokeWidth=1.3))
        d.add(
            String(
                118,
                60,
                "1 - N  generates",
                fontName="PRDBody",
                fontSize=6.5,
                fillColor=MUTED,
                textAnchor="start",
            )
        )

        d.drawOn(self.canv, 0, 0)


def build() -> Path:
    body, bold = _register_fonts()
    styles = _styles(body, bold)
    story: list = []

    story.append(Paragraph("Architecture Design Document", styles["title"]))
    story.append(Paragraph("Sign Language Gesture Recognizer", styles["subtitle"]))
    story.append(
        Paragraph(
            "<b>Course / Track:</b> On-the-Job Training (OJT) - Multimodal AI<br/>"
            "<b>Companion to:</b> PRD v1.1 (high-level architecture, patterns, entities, ER)<br/>"
            "<b>Document status:</b> Architecture Design v1.1 (custom-sign + diagram review)",
            styles["course"],
        )
    )

    meta = [
        ["Field", "Description"],
        ["Project Title", "Sign Language Gesture Recognizer"],
        ["Project Track", "Multimodal AI (Computer Vision / Video)"],
        ["Team Members &amp; IDs", "Divyanshi Vinod Talreja - 240410700035 (solo)"],
        ["Assigned Mentor", "Jayesh Golatkar"],
        ["Document Version &amp; Date", "v1.1 | 13 September 2026"],
        ["Scope of this PDF", "High-level architecture - patterns - entities - ER diagram"],
        [
            "Aligned product",
            "WLASL-100 CNN-LSTM (LRCN), React + FastAPI, JWT, custom signs, confidence gate tau",
        ],
    ]
    story.append(_table(meta, [2.1 * inch, 4.5 * inch], styles))
    story.append(
        Paragraph(
            "This document describes <b>how the system is structured</b>, not the full product "
            "requirements. Training WLASL-2000 and continuous sentence-level SLR remain out of scope.",
            styles["note"],
        )
    )

    # 1 High-level
    story.append(Paragraph("1. High-Level Architecture", styles["h1"]))
    story.append(
        Paragraph(
            "The system is a <b>layered client-server</b> application with a separate offline "
            "training path. Register/Login issues a JWT; protected pages call FastAPI. A short "
            "isolated-sign clip is sampled to 16 frames, encoded with MobileNetV2, sequenced with "
            "LSTM, classified over the shared WLASL-100 head, then passed through confidence gate "
            "tau. Custom signs are <b>user-scoped prototypes</b> (not a growing global Linear "
            "layer). SQLite stores metadata; clip files live on local/server disk. Weights and "
            "evaluation JSON are offline artifacts. The live API never trains on WLASL.",
            styles["body"],
        )
    )
    story.append(Paragraph("1.1 System context (online + offline)", styles["h2"]))
    story.append(_SystemDiagram())
    story.append(Spacer(1, 8))

    layers = [
        ["Layer", "Components"],
        [
            "Presentation",
            "React + Vite SPA - Login - Live Demo - Custom Sign - Accuracy Report - Dashboard - Limitations",
        ],
        [
            "API",
            "FastAPI under /api/v1 - Auth (JWT) - Predict - Custom signs - Metrics - Health - Classes",
        ],
        [
            "Vision / sequence",
            "OpenCV 16-frame sample -> MobileNetV2 (per frame) -> LSTM -> Linear(num_classes) -> softmax + tau",
        ],
        [
            "Data",
            "SQLite: users, custom_signs, clip_metadata, prediction_logs. Disk: custom clip files. Artifacts: model_v1.pt, label_map.json, metrics.json",
        ],
        [
            "Offline train",
            "WLASL-100 train/val/test -> CNN-LSTM fit -> Top-1/Top-5 eval -> write metrics.json / webcam_probe.json",
        ],
    ]
    story.append(_table(layers, [1.45 * inch, 5.15 * inch], styles))
    story.append(
        Paragraph(
            "UI pages: Login, Live Demo (Top-5 bars + rejection banner), Custom Sign enrollment, "
            "Accuracy Report, Dashboard (Recharts), Model Limitations / domain-shift.",
            styles["note"],
        )
    )

    story.append(Paragraph("1.2 Request vs offline paths", styles["h2"]))
    story.append(
        _bullets(
            [
                "<b>Online:</b> multipart clip -> JWT check -> frame pipeline -> infer -> tau gate -> JSON "
                "<font face='Courier'>{ rejected, threshold, top1, top5, latency_ms }</font>.",
                "<b>Custom sign:</b> at least 3 clips on disk; SQLite metadata; "
                "<b>user-scoped prototype store</b> (primary). The shared Linear(100) head is not "
                "expanded with other users' glosses. Optional local-only head expand is a fallback.",
                "<b>Offline:</b> dataset scripts produce weights and frozen metrics for the dashboard. "
                "The live API never trains on WLASL.",
            ],
            styles,
        )
    )

    story.append(Paragraph("1.3 Custom-sign architecture (user-scoped)", styles["h2"]))
    story.append(
        Paragraph(
            "Custom vocabulary must not leak across accounts. User A adding HELLO_CUSTOM must not "
            "change User B's 100-class WLASL head. Therefore the <b>primary</b> design is:",
            styles["body"],
        )
    )
    story.append(
        _bullets(
            [
                "<b>Shared backbone:</b> frozen CNN-LSTM produces a clip embedding for every request.",
                "<b>Global classifier:</b> Linear(num_classes=100) + tau gate for official WLASL glosses only.",
                "<b>Per-user prototype store:</b> after >=3 clips, store the mean embedding for that "
                "user's gloss. At predict time, compare the clip embedding to the caller's prototypes "
                "and to the global 100-way softmax; merge scores, then apply tau.",
                "<b>Not used as default:</b> growing a single global Linear to 101, 102, ... classes. "
                "That would mix User A and User B vocabularies.",
                "<b>Optional fallback:</b> expand a Linear head only in that user's private adapter "
                "(never written back as a shared model_v1.pt). Prototype remains the documented default.",
            ],
            styles,
        )
    )
    custom_cmp = [
        ["Approach", "Scope", "When used"],
        [
            "Prototype (primary)",
            "Per User.id",
            "Default for OJT: cheap, user-private, no global head rewrite",
        ],
        [
            "Local head expand (optional)",
            "That user only",
            "If GPU/time allows; adapter not shared across users",
        ],
        [
            "Global Linear grow",
            "All users (avoid)",
            "Not the architecture: would leak custom classes globally",
        ],
    ]
    story.append(_table(custom_cmp, [1.9 * inch, 1.5 * inch, 3.2 * inch], styles))

    # 2 Patterns
    story.append(Paragraph("2. Architecture Patterns", styles["h1"]))
    story.append(
        Paragraph(
            "Patterns below are the ones actually used in this student-scale product. Each maps to "
            "a concrete module so they can be explained in a viva without over-claiming enterprise "
            "frameworks.",
            styles["body"],
        )
    )
    patterns = [
        ["Pattern", "Where it appears", "Why"],
        [
            "Layered architecture",
            "React UI / FastAPI / PyTorch / SQLite",
            "Keeps presentation, contracts, inference, and persistence replaceable independently.",
        ],
        [
            "Client-server + REST",
            "Axios -> /api/v1",
            "Mandated full-stack delivery; FastAPI OpenAPI docs for tests and demo.",
        ],
        [
            "Pipes and filters",
            "Video -> 16 frames -> CNN -> LSTM -> softmax -> tau",
            "Classic LRCN pipeline; each stage is unit-testable (sampler, top-k, gate).",
        ],
        [
            "Sequential spatio-temporal fusion (LRCN)",
            "CNN per frame; LSTM over the sequence",
            "One RGB stream: spatial then temporal. Not a two-branch RGB+pose fusion.",
        ],
        [
            "Repository",
            "SQLAlchemy metadata only",
            "Users, custom_signs, clip_metadata, logs. Video bytes stay on disk.",
        ],
        [
            "Strategy",
            "Custom-sign update",
            "Primary: per-user prototype. Optional: local-only head expand. Not a global class grow.",
        ],
        [
            "Configurable model architecture",
            "CNNLSTM(num_classes=N) + label_map.json",
            "Shared head N=100 (or 200/300 later). Not named Factory unless a ModelFactory exists.",
        ],
        [
            "Token session",
            "JWT Bearer on protected routes",
            "Basic register/login; no OAuth provider required for OJT.",
        ],
        [
            "Offline / online split",
            "Colab train vs CPU infer",
            "Weights and metrics.json are build artifacts; demo hosts stay CPU-only.",
        ],
    ]
    story.append(_table(patterns, [1.45 * inch, 2.15 * inch, 3.0 * inch], styles))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>How the patterns compose</b>", styles["h2"]))
    story.append(
        Paragraph(
            "A Live Demo request crosses layers (client-server + JWT), then a pipe of filters "
            "(frames -> CNN -> LSTM -> tau gate). Multimodal fusion is "
            "<b>sequential spatio-temporal LRCN</b>: RGB frames provide hand shape/pose; the LSTM "
            "models motion over the 16 embeddings. Persistence is metadata-only in SQLite. "
            "Custom-sign strategy defaults to user-scoped prototypes. "
            "<font face='Courier'>num_classes</font> configures the shared WLASL head only.",
            styles["body"],
        )
    )

    # 3 Entities
    story.append(Paragraph("3. Entities", styles["h1"]))
    story.append(
        Paragraph(
            "Entities fall into three groups: <b>persisted</b> SQLite rows, <b>file artifacts</b> "
            "(not tables), and <b>transient</b> objects that live for one request.",
            styles["body"],
        )
    )

    story.append(Paragraph("3.1 Persisted (SQLite)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>User</b> - demo account; owns custom signs and optional prediction logs.",
            styles["body"],
        )
    )
    story.append(
        _table(
            [
                ["Attribute", "Type", "Notes"],
                ["id", "INTEGER PK", "Surrogate key"],
                ["email", "TEXT UNIQUE", "Login identifier"],
                ["password_hash", "TEXT", "Never store plaintext"],
                ["created_at", "DATETIME", "Account created"],
            ],
            [1.6 * inch, 1.6 * inch, 3.4 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>CustomSign</b> - a user-defined gloss (up to 10 per user). Scoped to "
            "<font face='Courier'>user_id</font>; does <b>not</b> grow the shared 100-class Linear head.",
            styles["body"],
        )
    )
    story.append(
        _table(
            [
                ["Attribute", "Type", "Notes"],
                ["id", "INTEGER PK", "Surrogate key"],
                ["user_id", "INTEGER FK -> User", "Owner"],
                ["gloss", "TEXT", "Display / predict label"],
                ["status", "TEXT", "collecting | ready | failed"],
                ["created_at", "DATETIME", "Enrollment started"],
            ],
            [1.6 * inch, 1.8 * inch, 3.2 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>CustomSignClip</b> - one recorded example; at least 3 clips required before fine-tune / prototype.",
            styles["body"],
        )
    )
    story.append(
        _table(
            [
                ["Attribute", "Type", "Notes"],
                ["id", "INTEGER PK", "Surrogate key"],
                ["custom_sign_id", "INTEGER FK -> CustomSign", "Parent sign"],
                ["path", "TEXT", "Pointer to disk file; the blob is not in SQLite"],
                ["duration_ms", "INTEGER", "Clip length check"],
            ],
            [1.7 * inch, 2.1 * inch, 2.8 * inch],
            styles,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>PredictionLog</b> (optional, privacy-safe) - outcome metadata only; raw webcam video is "
            "<b>not</b> stored by default.",
            styles["body"],
        )
    )
    story.append(
        _table(
            [
                ["Attribute", "Type", "Notes"],
                ["id", "INTEGER PK", "Surrogate key"],
                ["user_id", "INTEGER FK -> User", "Who ran predict"],
                ["top1", "TEXT NULL", "Null when rejected"],
                ["p_max", "FLOAT", "Max softmax; compared to tau"],
                ["rejected", "BOOLEAN", "True if p_max &lt; tau"],
                ["latency_ms", "INTEGER", "End-to-end infer time"],
                ["created_at", "DATETIME", "When the call ran"],
            ],
            [1.5 * inch, 1.9 * inch, 3.2 * inch],
            styles,
        )
    )

    story.append(Paragraph("3.2 File / config artifacts (logical, not SQL)", styles["h2"]))
    artifacts = [
        ["Entity", "Storage", "Role"],
        [
            "GlossVocabulary",
            "label_map.json",
            "Shared WLASL-100 ids only (not other users' custom glosses)",
        ],
        [
            "ModelArtifact",
            "model_v1.pt + checksum",
            "Shared CNN-LSTM; num_classes=100 (or 200/300 later)",
        ],
        [
            "CustomPrototypeStore",
            "Per-user vectors on disk / SQLite BLOB",
            "Mean LSTM embedding per custom gloss; private to User.id",
        ],
        [
            "EvalReport",
            "metrics.json, webcam_probe.json",
            "Dashboard + Limitations / domain-shift page",
        ],
        [
            "CustomClipFile",
            "local/server disk .webm/.mp4",
            "Bytes of enrolled clips; SQLite holds path + duration only",
        ],
    ]
    story.append(_table(artifacts, [1.7 * inch, 2.2 * inch, 2.7 * inch], styles))

    story.append(Paragraph("3.3 Transient (request-scoped)", styles["h2"]))
    trans = [
        ["Entity", "Fields / meaning"],
        ["VideoClip", "Uploaded or recorded .webm/.mp4 bytes for one isolated sign"],
        ["FrameSequence", "16 x 224x224 RGB tensors, ImageNet-normalized"],
        [
            "PredictionResult",
            "{ rejected, threshold, top1, top5: [{gloss, score}], latency_ms }",
        ],
    ]
    story.append(_table(trans, [1.7 * inch, 4.9 * inch], styles))
    story.append(
        Paragraph(
            "WLASL training videos stay on disk / Kaggle (not ER rows). Custom enrollment videos also "
            "stay on disk; <font face='Courier'>CustomSignClip.path</font> is metadata only.",
            styles["note"],
        )
    )

    # 4 ER
    story.append(Paragraph("4. Entity-Relationship Diagram", styles["h1"]))
    story.append(
        Paragraph(
            "Crow's-foot cardinalities for the persisted schema. File artifacts "
            "(<font face='Courier'>label_map.json</font>, weights, metrics) sit beside the database "
            "and are referenced by the API, not by foreign keys.",
            styles["body"],
        )
    )
    story.append(_ERDiagram())
    story.append(Spacer(1, 8))

    cards = [
        ["Relationship", "Cardinality", "Rule"],
        ["User owns CustomSign", "1 - N", "A user may enroll up to ~10 custom glosses in v1"],
        [
            "CustomSign has CustomSignClip",
            "1 - N",
            "At least 3 clips before status can become ready",
        ],
        ["User generates PredictionLog", "1 - N", "Optional; no video blob on the row"],
    ]
    story.append(_table(cards, [2.2 * inch, 1.3 * inch, 3.1 * inch], styles))
    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Integrity notes</b>", styles["h2"]))
    story.append(
        _bullets(
            [
                "ON DELETE CASCADE: User -> CustomSign -> clip_metadata; also delete that user's "
                "prototype files and disk clips.",
                "Gloss uniqueness: unique (user_id, gloss). The same English name may exist for two users.",
                "Shared predict uses label_map.json + model_v1.pt (100 classes). Custom scores come "
                "only from the authenticated user's prototype store.",
            ],
            styles,
        )
    )

    story.append(Paragraph("5. Alignment with PRD v1.1", styles["h1"]))
    story.append(
        _bullets(
            [
                "Shared <font face='Courier'>num_classes</font> is the WLASL head (100, later 200/300), "
                "not a table of all users' custom glosses.",
                "Custom signs are user-scoped prototypes (PRD allows head update or prototype; this "
                "architecture picks prototype as default to avoid a global class leak).",
                "SQLite stores clip_metadata; video files are on disk (PRD wording aligned).",
                "Confidence rejection is a rule on PredictionResult / PredictionLog.rejected.",
                "Domain-shift report is EvalReport (webcam_probe.json).",
                "Out of scope: continuous SLR, WLASL-2000 train, OAuth, mobile apps, microservices.",
            ],
            styles,
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "End of Architecture Design v1.1 - Sign Language Gesture Recognizer - "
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
        title="Sign Language Gesture Recognizer - Architecture Design v1.1",
        author="Divyanshi Vinod Talreja",
        subject="Polaris School of Technology - OJT Architecture Design",
    )
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
