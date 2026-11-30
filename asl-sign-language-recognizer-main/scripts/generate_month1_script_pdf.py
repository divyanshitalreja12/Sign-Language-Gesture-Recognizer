#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Month 1 viva pack: milestones, PRD/architecture versioning, papers, 5-minute script."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Month1-Viva-Script.pdf"
LOGO = ROOT / "docs" / "assets" / "polaris-logo.png"

NAVY = colors.Color(26 / 255, 54 / 255, 93 / 255)
TABLE_HEAD = colors.Color(235 / 255, 248 / 255, 255 / 255)
TABLE_GRID = colors.Color(180 / 255, 198 / 255, 220 / 255)
ORANGE = colors.Color(245 / 255, 166 / 255, 35 / 255)
BODY = colors.Color(0.12, 0.12, 0.12)
MUTED = colors.Color(0.35, 0.38, 0.42)
SCRIPT_BG = colors.Color(248 / 255, 250 / 255, 252 / 255)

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
        "m1_title",
        parent=base["Title"],
        fontName=bold,
        fontSize=20,
        leading=24,
        textColor=NAVY,
        spaceAfter=4,
        alignment=TA_LEFT,
    )
    s["subtitle"] = ParagraphStyle(
        "m1_sub",
        parent=base["Normal"],
        fontName=bold,
        fontSize=14,
        leading=18,
        textColor=NAVY,
        spaceAfter=10,
    )
    s["course"] = ParagraphStyle(
        "m1_course",
        parent=base["Normal"],
        fontName=body,
        fontSize=10,
        leading=13,
        textColor=BODY,
        spaceAfter=12,
    )
    s["h1"] = ParagraphStyle(
        "m1_h1",
        parent=base["Heading1"],
        fontName=bold,
        fontSize=13,
        leading=16,
        textColor=NAVY,
        spaceBefore=14,
        spaceAfter=8,
    )
    s["h2"] = ParagraphStyle(
        "m1_h2",
        parent=base["Heading2"],
        fontName=bold,
        fontSize=11,
        leading=14,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    s["body"] = ParagraphStyle(
        "m1_body",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "m1_bullet",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=12.5,
        textColor=BODY,
        leftIndent=8,
        spaceAfter=2,
    )
    s["cell"] = ParagraphStyle(
        "m1_cell",
        parent=base["Normal"],
        fontName=body,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["cell_b"] = ParagraphStyle(
        "m1_cell_b",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=BODY,
    )
    s["head_cell"] = ParagraphStyle(
        "m1_head",
        parent=base["Normal"],
        fontName=bold,
        fontSize=9,
        leading=11.5,
        textColor=NAVY,
    )
    s["note"] = ParagraphStyle(
        "m1_note",
        parent=base["Normal"],
        fontName=body,
        fontSize=8.5,
        leading=11,
        textColor=MUTED,
        spaceAfter=8,
    )
    s["script"] = ParagraphStyle(
        "m1_script",
        parent=base["Normal"],
        fontName=body,
        fontSize=9.5,
        leading=13,
        textColor=BODY,
        alignment=TA_JUSTIFY,
        spaceAfter=7,
    )
    s["time"] = ParagraphStyle(
        "m1_time",
        parent=base["Normal"],
        fontName=bold,
        fontSize=10,
        leading=13,
        textColor=NAVY,
        spaceBefore=8,
        spaceAfter=4,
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
    canvas.line(MARGIN_L, page_h - 0.88 * inch, page_w - MARGIN_R, page_h - 0.88 * inch)
    canvas.setFont("PRDBody", 8)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(
        page_w / 2,
        0.4 * inch,
        f"Polaris School of Technology - Month 1 Viva Pack - Page {doc.page}",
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


def _script_block(lines: list[str], styles: dict) -> Table:
    paras = [Paragraph(line, styles["script"]) for line in lines]
    t = Table([[p] for p in paras], colWidths=[6.6 * inch], hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SCRIPT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, TABLE_GRID),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 8),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
            ]
        )
    )
    return t


def build() -> Path:
    body, bold = _register_fonts()
    styles = _styles(body, bold)
    story: list = []

    story.append(Paragraph("Month 1 Viva Pack + 5-Minute Script", styles["title"]))
    story.append(Paragraph("Sign Language Gesture Recognizer", styles["subtitle"]))
    story.append(
        Paragraph(
            "<b>Course / Track:</b> OJT - Multimodal AI<br/>"
            "<b>Speaker:</b> Divyanshi Vinod Talreja (240410700035) - solo<br/>"
            "<b>Mentor:</b> Jayesh Golatkar<br/>"
            "<b>Window:</b> Viva 1, 15-22 September 2026<br/>"
            "<b>Document:</b> v1.0 | 13 September 2026",
            styles["course"],
        )
    )
    story.append(
        Paragraph(
            "Use this PDF as a Month 1 summary and as a spoken script. Target length: "
            "<b>5 minutes</b> (~700 words). Grey boxes are meant to be read aloud. "
            "Tables are for the examiner or for you if you freeze.",
            styles["note"],
        )
    )

    # 1 Milestones
    story.append(
        Paragraph("1. First-month milestones (what Month 1 actually delivered)", styles["h1"])
    )
    story.append(
        Paragraph(
            "OJT Month 1 is design-and-foundation, not a trained 100-class demo. "
            "The official Viva 1 bar is: data explored, frame pipeline started, a tiny CNN-LSTM "
            "overfit, API contracts sketched. Documents below are the graded Month 1 artifacts.",
            styles["body"],
        )
    )
    miles = [
        ["When", "Milestone", "Status for viva"],
        [
            "30 Aug - 3 Sep",
            "PRD v1.0 on official Polaris template (WLASL-100 CNN-LSTM, React + FastAPI)",
            "Done - then revised",
        ],
        [
            "Early Sep (review)",
            "PRD v1.1: custom sign, confidence rejection, interactive Top-5, domain-shift page, num_classes",
            "Done - current PRD",
        ],
        [
            "6 Sep",
            "GitHub layout planned: frontend/, backend/, ml/, docs/ (repo as per OJT calendar)",
            "In progress / next",
        ],
        [
            "13 Sep",
            "Architecture Design v1.0: HLD, patterns, entities, ER",
            "Done - then revised",
        ],
        [
            "13 Sep (review)",
            "Architecture Design v1.1: user-scoped prototypes, disk vs SQLite, full system diagram",
            "Done - current architecture",
        ],
        [
            "Month 1 reading",
            "LRCN (Donahue et al., CVPR 2015) + WLASL (Li et al., WACV 2020) notes for viva",
            "Done - Section 4",
        ],
        [
            "15-22 Sep (Viva 1)",
            "Defend scope; show docs; next: 5-class overfit + FastAPI stubs",
            "This session",
        ],
    ]
    story.append(_table(miles, [1.35 * inch, 3.45 * inch, 1.8 * inch], styles))

    # 2 PRD versions
    story.append(Paragraph("2. PRD versioning and improvements", styles["h1"]))
    story.append(
        Paragraph(
            "The PRD is the contract. v1.0 locked the simplest valid product. v1.1 made it "
            "feel like a product without promising WLASL-2000 or continuous signing.",
            styles["body"],
        )
    )
    prd = [
        ["Version", "Date", "What changed and why"],
        [
            "PRD v1.0",
            "2 Sep 2026",
            "Isolated WLASL-100, LRCN CNN-LSTM, React + FastAPI, JWT, Top-1/Top-5 vs VGG-GRU, "
            "webcam demo, dashboard, tests. Continuous SLR out of scope.",
        ],
        [
            "PRD v1.1",
            "2 Sep 2026",
            "1) num_classes configurable (100 now; 200/300 later, not 2000). "
            "2) Custom-sign enrollment (>=3 clips). "
            "3) Confidence rejection tau (default 0.40) - never force a gloss. "
            "4) Interactive Top-5 bars (e.g. HELLO 62% | THANK-YOU 18%). "
            "5) Limitations / webcam domain-shift report.",
        ],
    ]
    story.append(_table(prd, [1.15 * inch, 1.15 * inch, 4.3 * inch], styles))
    story.append(
        Paragraph(
            "Honest metrics stay: Top-1 >= 30%, Top-5 >= 55% on signer-independent WLASL-100 "
            "(VGG-GRU paper baseline 25.97% / 55.04%). I3D 65.89% is literature context only.",
            styles["note"],
        )
    )

    # 3 Architecture versions
    story.append(Paragraph("3. Architecture designs and improvements", styles["h1"]))
    arch = [
        ["Version", "What it contained", "Review fix in v1.1"],
        [
            "Arch v1.0",
            "Layers, REST, pipes-and-filters, LRCN fusion, JWT, ER (User-CustomSign-Clip-Log), "
            "simple Webcam-React-FastAPI-CNN-LSTM strip",
            "-",
        ],
        [
            "Arch v1.1",
            "Same foundation plus three fixes",
            "1) Custom signs are user-scoped prototypes (do not grow a global Linear to 101+). "
            "2) SQLite = clip_metadata; files on disk. "
            "3) Full diagram: JWT, API routes, predict vs custom path, offline train. "
            "Also: 'configurable model architecture' not Factory; fusion = sequential LRCN, not two-stream.",
        ],
    ]
    story.append(_table(arch, [1.15 * inch, 2.35 * inch, 3.1 * inch], styles))
    story.append(
        Paragraph(
            "One-line viva architecture: React SPA (JWT) -> FastAPI -> 16 frames -> MobileNetV2 -> "
            "LSTM -> Linear(100) -> tau gate. Offline Colab/Kaggle writes model_v1.pt. "
            "Live API never trains on WLASL.",
            styles["body"],
        )
    )

    # 4 Papers
    story.append(Paragraph("4. Research papers (Month 1 reading)", styles["h1"]))
    papers = [
        ["Paper", "Role in this project", "What I will say if asked"],
        [
            "Donahue et al. Long-term Recurrent Convolutional Networks. CVPR 2015. arXiv:1411.4389",
            "Grounding architecture: CNN per frame, LSTM over time, end-to-end video recognition (LRCN)",
            "We instantiate LRCN for isolated ASL, not caption generation. Spatial = RGB/hand shape; "
            "temporal = motion. Sequential fusion, not RGB+pose dual stream.",
        ],
        [
            "Li et al. Word-level Deep Sign Language Recognition (WLASL). WACV 2020",
            "Dataset + protocol: WLASL-100, signer-independent nslt_100.json, VGG-GRU / I3D numbers",
            "We train the smallest official subset. We compare to VGG-GRU (CNN-RNN like us), not I3D SOTA. "
            "~2038 clips, 100 glosses.",
        ],
    ]
    story.append(_table(papers, [2.15 * inch, 2.15 * inch, 2.3 * inch], styles))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Extra talking points (only if asked)</b>", styles["h2"]))
    story.append(
        _bullets(
            [
                "Multimodal track: spatio-temporal (frames + sequence), not text+image VLM.",
                "Signer-independent split: test signers are not in train - harder, more honest.",
                "Domain shift: WLASL is dictionary-style video; webcam is messier - that is a planned report, not a surprise failure.",
            ],
            styles,
        )
    )

    # 5 Script
    story.append(Paragraph("5. Five-minute spoken script (read the grey boxes)", styles["h1"]))
    story.append(
        Paragraph(
            "Pace: about 130-140 words per minute. Do not read the tables. If cut short, skip "
            "Section C details and jump to close.",
            styles["note"],
        )
    )

    story.append(Paragraph("0:00 - 0:40  |  Open + problem", styles["time"]))
    story.append(
        _script_block(
            [
                "Good morning. I am Divyanshi Vinod Talreja. This is a solo Multimodal AI OJT "
                "project: Sign Language Gesture Recognizer, mentored by Jayesh Golatkar.",
                "The problem is simple: Deaf and hard-of-hearing users, and accessibility teams, "
                "still lack a small webcam tool that turns one American Sign Language word into "
                "text. Research demos stay in notebooks. We are not building sentence translation "
                "or a 2000-word dictionary. Month 1 is the contract and the architecture.",
            ],
            styles,
        )
    )

    story.append(Paragraph("0:40 - 1:45  |  PRD and how it improved", styles["time"]))
    story.append(
        _script_block(
            [
                "The Product Requirement Document is version 1.1, dated 2 September 2026, on the "
                "official Polaris template.",
                "Version 1.0 locked the simplest valid product: isolated word-level recognition on "
                "WLASL-100, a CNN-LSTM following Long-term Recurrent Convolutional Networks from "
                "CVPR 2015, served with React and FastAPI, evaluated with Top-1 and Top-5 on the "
                "official signer-independent split.",
                "Version 1.1 did not change that core. It made the product honest and usable. "
                "The classifier head is parameterized by num_classes so we can later try 200 or 300 "
                "words without a rewrite - we still do not promise 2000. Users can enroll a custom "
                "sign with at least three clips. If the model is unsure, it rejects instead of "
                "forcing a wrong word. The UI shows an interactive Top-5, for example HELLO at 62 "
                "percent and THANK-YOU at 18 percent. And we will report webcam domain shift, not "
                "only WLASL test accuracy.",
            ],
            styles,
        )
    )

    story.append(Paragraph("1:45 - 3:05  |  Architecture and how it improved", styles["time"]))
    story.append(
        _script_block(
            [
                "Architecture Design is now version 1.1. Layers are: React for login, live demo, "
                "custom signs, dashboard, and a limitations page; FastAPI with JWT for predict, "
                "metrics, and health; OpenCV sampling sixteen frames; MobileNetV2 then LSTM then "
                "a 100-way softmax and a confidence gate. Training is offline on Colab or Kaggle. "
                "The live API never trains on WLASL.",
                "Review feedback fixed three things. First, custom signs are per user. We store "
                "prototype embeddings for that account. We do not grow one global Linear layer "
                "to 101 classes, because User A's private sign must not appear for User B. "
                "Second, SQLite stores metadata and file paths; the video files sit on disk. "
                "Third, the diagram now shows JWT, both predict and custom-sign paths, the "
                "database, and the offline training strip - not only Webcam to CNN.",
                "Patterns I can name: layered, REST, pipes-and-filters, sequential LRCN fusion, "
                "repository, strategy for prototypes, JWT session, offline-online split.",
            ],
            styles,
        )
    )

    story.append(Paragraph("3:05 - 4:10  |  Papers + Month 1 technical next step", styles["time"]))
    story.append(
        _script_block(
            [
                "Two papers ground the work. Donahue and colleagues, CVPR 2015, proposed LRCN: "
                "a CNN extracts a vector from each frame; an LSTM reads the sequence. We use "
                "that for recognition, not for generating English captions. Li and colleagues, "
                "WACV 2020, released WLASL. We use the 100-gloss subset and their signer-independent "
                "split. Their VGG-GRU baseline is about 26 percent Top-1 and 55 percent Top-5. "
                "That is our fair CNN-RNN comparison. I3D is higher, but it is not our model.",
                "For the rest of Month 1 and Viva 1 close-out: explore WLASL-100, finish the "
                "sixteen-frame sampler, overfit a CNN-LSTM on five glosses to prove the loop "
                "works, and stub FastAPI health and predict contracts. Full 100-class training "
                "is Month 2.",
            ],
            styles,
        )
    )

    story.append(Paragraph("4:10 - 5:00  |  What we are not doing + close", styles["time"]))
    story.append(
        _script_block(
            [
                "Explicitly out of scope: continuous sentence recognition, training 2000 classes, "
                "transformers or I3D as the graded model, and 30-FPS live captions. That keeps "
                "the OJT finishable.",
                "To summarize: Month 1 delivered a versioned PRD, a versioned architecture that "
                "matches it, and a paper-backed plan. Next month we train and wire the webcam "
                "demo. I am happy to take questions.",
            ],
            styles,
        )
    )

    story.append(Paragraph("6. If the examiner asks (30-second answers)", styles["h1"]))
    qa = [
        ["Question", "Answer"],
        [
            "Where is multimodal?",
            "Spatio-temporal: RGB frames (spatial) + LSTM over time (motion). Not CLIP or pose+RGB.",
        ],
        [
            "Why not I3D / transformers?",
            "PRD is CNN-LSTM. I3D is a literature upper bound. Student GPU + CPU demo favor MobileNetV2.",
        ],
        [
            "Why prototypes for custom signs?",
            "Custom classes are per user. Growing a shared 100-way head would leak User A's signs to User B.",
        ],
        [
            "What is done vs next?",
            "Done: PRD v1.1, Arch v1.1, papers. Next: 5-class overfit, API stubs, then Month 2 full train.",
        ],
    ]
    story.append(_table(qa, [1.8 * inch, 4.8 * inch], styles))
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "End of Month 1 Viva Pack v1.0 - Sign Language Gesture Recognizer - "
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
        title="Month 1 Viva Pack + 5-Minute Script",
        author="Divyanshi Vinod Talreja",
        subject="Polaris School of Technology - OJT Month 1",
    )
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path}")
