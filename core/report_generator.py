"""
PDF report generator using ReportLab Platypus.

Report sections:
  1. Header — candidate name (if available), date, overall scores
  2. Role Prediction — probability distribution, model agreement, key features
  3. Skill Inventory — categorised table with section provenance
  4. JD Semantic Match — score breakdown, match type legend, skill grid
  5. Skill Gap & Learning Path — prioritised table with resources
  6. Resume Quality — dimension breakdown, section checklist
  7. Improvement Recommendations — priority-ordered with rationale
  8. Pipeline Transparency — what each algorithm does

Design decisions:
  - Monochrome palette (black / grays) — professional, recruiter-safe
  - No decorative elements — every element encodes information
  - ReportLab Platypus for reflow — no manual coordinate math
"""

import io
from datetime import datetime
from typing import Dict, List, Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, PageBreak,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT


# ── Palette ────────────────────────────────────────────────────────────────────
BLACK    = colors.HexColor("#111111")
GRAY_800 = colors.HexColor("#1f2937")
GRAY_600 = colors.HexColor("#4b5563")
GRAY_400 = colors.HexColor("#9ca3af")
GRAY_200 = colors.HexColor("#e5e7eb")
GRAY_50  = colors.HexColor("#f9fafb")
BLUE     = colors.HexColor("#2563eb")
BLUE_LT  = colors.HexColor("#dbeafe")
GREEN    = colors.HexColor("#16a34a")
GREEN_LT = colors.HexColor("#dcfce7")
AMBER    = colors.HexColor("#d97706")
AMBER_LT = colors.HexColor("#fef3c7")
RED      = colors.HexColor("#dc2626")
RED_LT   = colors.HexColor("#fee2e2")
WHITE    = colors.white


def _score_color(score: int):
    if score >= 75: return GREEN, GREEN_LT
    if score >= 50: return AMBER, AMBER_LT
    return RED, RED_LT


def _priority_color(label: str):
    if label == "High":   return RED,   RED_LT
    if label == "Medium": return AMBER, AMBER_LT
    return GREEN, GREEN_LT


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    def s(name, **kw) -> ParagraphStyle:
        parent = kw.pop("parent", base["Normal"])
        return ParagraphStyle(name, parent=parent, **kw)

    return {
        "h1": s("H1", fontSize=20, fontName="Helvetica-Bold",
                 textColor=BLACK, spaceAfter=2*mm, leading=24,
                 letterSpacing=-0.5),
        "h2": s("H2", fontSize=12, fontName="Helvetica-Bold",
                 textColor=BLACK, spaceBefore=5*mm, spaceAfter=2*mm),
        "h3": s("H3", fontSize=10, fontName="Helvetica-Bold",
                 textColor=GRAY_800, spaceAfter=1*mm),
        "body": s("Body", fontSize=9, fontName="Helvetica",
                  textColor=GRAY_800, leading=13, spaceAfter=2*mm),
        "small": s("Small", fontSize=8, fontName="Helvetica",
                   textColor=GRAY_600, leading=11),
        "label": s("Label", fontSize=8, fontName="Helvetica-Bold",
                   textColor=GRAY_600),
        "mono": s("Mono", fontSize=8, fontName="Courier",
                  textColor=BLUE, leading=11),
        "footer": s("Footer", fontSize=7, fontName="Helvetica",
                    textColor=GRAY_400, alignment=TA_CENTER),
        "center": s("Center", fontSize=9, fontName="Helvetica",
                    textColor=GRAY_800, alignment=TA_CENTER),
        "score_num": s("ScoreNum", fontSize=28, fontName="Helvetica-Bold",
                       textColor=BLACK, alignment=TA_CENTER, leading=32),
        "score_lbl": s("ScoreLbl", fontSize=8, fontName="Helvetica-Bold",
                       textColor=GRAY_600, alignment=TA_CENTER,
                       letterSpacing=0.5),
        "score_note": s("ScoreNote", fontSize=7, fontName="Helvetica",
                        textColor=GRAY_400, alignment=TA_CENTER),
    }


# ── Helper: text-bar ───────────────────────────────────────────────────────────
def _text_bar(score: int, width: int = 20) -> str:
    """Render a Unicode block-char progress bar for table cells."""
    filled = int(score / 100 * width)
    return "█" * filled + "░" * (width - filled)


# ── Helper: section divider ────────────────────────────────────────────────────
def _divider(W: float) -> HRFlowable:
    return HRFlowable(width=W, thickness=0.5, color=GRAY_200,
                      spaceAfter=3*mm, spaceBefore=1*mm)


# ── Score card cell ────────────────────────────────────────────────────────────
def _score_card(label: str, value: Any, note: str, ST: Dict,
                color_fn=None) -> Table:
    if isinstance(value, int) and color_fn:
        c, _ = color_fn(value)
        val_style = ParagraphStyle("sv", parent=ST["score_num"],
                                   textColor=c)
        val_str = str(value)
    else:
        val_style = ST["score_num"]
        val_str = str(value)

    rows = [
        [Paragraph(label, ST["score_lbl"])],
        [Paragraph(val_str, val_style)],
        [Paragraph(note,  ST["score_note"])],
    ]
    t = Table(rows, colWidths=[55*mm])
    t.setStyle(TableStyle([
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("BACKGROUND",    (0,0), (-1,-1), GRAY_50),
        ("BOX",           (0,0), (-1,-1), 0.5, GRAY_200),
        ("ROUNDEDCORNERS",[4]),
    ]))
    return t


def generate_pdf_report(analysis: Dict) -> bytes:
    buf = io.BytesIO()
    W_page, H_page = A4
    margin = 18*mm
    W = W_page - 2*margin

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=margin, rightMargin=margin,
        topMargin=margin, bottomMargin=margin,
    )

    ST = _styles()
    story: List[Any] = []

    prediction  = analysis.get("prediction", {})
    quality     = analysis.get("quality", {})
    skills      = analysis.get("skills", [])
    skill_by_cat= analysis.get("skill_by_category", {})
    sections    = analysis.get("sections", {})
    recs        = analysis.get("recommendations", [])
    top_role    = analysis.get("top_role", "Unknown")
    has_jd      = analysis.get("has_jd", False)
    match       = analysis.get("match", {})
    gap         = analysis.get("gap_analysis", [])
    word_count  = analysis.get("word_count", 0)

    # ══════════════════════════════════════════════════════════════════════════
    # 1. HEADER
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("Resume Analysis Report", ST["h1"]))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%B %d, %Y  ·  %H:%M')}  ·  "
        f"Resume Intelligence Platform",
        ST["small"],
    ))
    story.append(_divider(W))

    # Score summary row
    q_score = quality.get("score", 0)
    conf_pct = f"{prediction.get('confidence', 0)*100:.0f}%"

    if has_jd:
        m_score = match.get("overall_score", 0)
        card_data = [[
            _score_card("RESUME QUALITY", q_score,
                        f"{word_count} words · {len(skills)} skills",
                        ST, _score_color),
            _score_card("PREDICTED ROLE", top_role,
                        f"{conf_pct} confidence · ML ensemble", ST),
            _score_card("JD MATCH", m_score,
                        "semantic + skill analysis", ST, _score_color),
        ]]
        col_w = [W/3] * 3
    else:
        card_data = [[
            _score_card("RESUME QUALITY", q_score,
                        f"{word_count} words · {len(skills)} skills",
                        ST, _score_color),
            _score_card("PREDICTED ROLE", top_role,
                        f"{conf_pct} confidence · ML ensemble", ST),
        ]]
        col_w = [W/2] * 2

    story.append(Table(card_data, colWidths=col_w,
                       style=TableStyle([
                           ("ALIGN",   (0,0), (-1,-1), "CENTER"),
                           ("VALIGN",  (0,0), (-1,-1), "TOP"),
                           ("LEFTPADDING",  (0,0), (-1,-1), 4),
                           ("RIGHTPADDING", (0,0), (-1,-1), 4),
                       ])))
    story.append(Spacer(1, 4*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. ROLE PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    story.append(_divider(W))
    story.append(Paragraph(
        "Role Prediction  ·  Logistic Regression + Random Forest ensemble",
        ST["h2"]
    ))

    # Explanation
    story.append(Paragraph(prediction.get("explanation", ""), ST["body"]))

    # Agreement badge
    agree = prediction.get("model_agreement", False)
    badge_text = (
        "✓  LR and RF models independently selected the same role."
        if agree else
        f"△  Models disagree — LR: {prediction.get('lr_prediction','')}  "
        f"RF: {prediction.get('rf_prediction','')}"
    )
    story.append(Paragraph(badge_text, ST["small"]))
    story.append(Spacer(1, 2*mm))

    # Probability table
    preds = prediction.get("predictions", [])[:5]
    if preds:
        rows = [["Role", "Probability", "Signal"]]
        for role, prob in preds:
            pct = int(prob * 100)
            rows.append([
                role,
                f"{pct}%",
                _text_bar(pct, 18),
            ])
        t = Table(rows, colWidths=[W*0.46, W*0.12, W*0.42])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
            ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0), (-1,-1), 8),
            ("TEXTCOLOR",     (0,0), (-1,0), GRAY_800),
            ("TEXTCOLOR",     (2,1), (2,-1), BLUE),
            ("FONTNAME",      (2,1), (2,-1), "Courier"),
            ("ALIGN",         (1,0), (1,-1), "CENTER"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
            ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ]))
        story.append(t)

    # Top features
    feats = prediction.get("top_features", [])
    if feats:
        story.append(Spacer(1, 2*mm))
        story.append(Paragraph(
            f"Key TF-IDF features for '{top_role}': "
            + "  ·  ".join(feats),
            ST["mono"],
        ))

    # ══════════════════════════════════════════════════════════════════════════
    # 3. SKILL INVENTORY
    # ══════════════════════════════════════════════════════════════════════════
    story.append(_divider(W))
    story.append(Paragraph(
        f"Skill Inventory  ·  {len(skills)} skills detected via spaCy EntityRuler",
        ST["h2"]
    ))

    cat_order = ["Frontend", "Backend", "Database", "DevOps / Cloud",
                 "Data & ML", "Tools & Practices", "Other"]
    for cat in cat_order:
        cat_skills = skill_by_cat.get(cat, [])
        if not cat_skills:
            continue
        row = [
            [Paragraph(cat, ST["label"]),
             Paragraph(", ".join(sorted(cat_skills)), ST["body"])],
        ]
        ct = Table(row, colWidths=[W*0.22, W*0.78])
        ct.setStyle(TableStyle([
            ("TOPPADDING",    (0,0), (-1,-1), 2),
            ("BOTTOMPADDING", (0,0), (-1,-1), 2),
            ("LEFTPADDING",   (0,0), (-1,-1), 0),
            ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ]))
        story.append(ct)

    # ══════════════════════════════════════════════════════════════════════════
    # 4. JD SEMANTIC MATCH  (only if JD was provided)
    # ══════════════════════════════════════════════════════════════════════════
    if has_jd:
        story.append(_divider(W))
        story.append(Paragraph(
            "Job Description Match  ·  TF-IDF cosine similarity + concept expansion",
            ST["h2"]
        ))

        story.append(Paragraph(match.get("explanation", ""), ST["body"]))
        story.append(Spacer(1, 1*mm))

        # Score metrics table
        sem_s  = match.get("semantic_similarity", 0)
        skill_s= match.get("skill_match_score", 0)
        ex_n   = match.get("exact_matches", 0)
        sem_n  = match.get("semantic_matches", 0)
        tot    = match.get("total_jd_skills", 0)
        overall= match.get("overall_score", 0)

        metrics = [
            ["Metric", "Value", "Bar"],
            ["Overall match score (45% semantic + 55% skill)",
             f"{overall}%", _text_bar(overall)],
            ["TF-IDF cosine similarity (post concept-expansion)",
             f"{sem_s}%", _text_bar(int(sem_s))],
            ["Skill coverage (weighted: exact > semantic > alias)",
             f"{skill_s}%", _text_bar(int(skill_s))],
            [f"Exact matches  ({ex_n} of {tot} JD skills)",
             f"{ex_n}", ""],
            [f"Semantic / alias matches  ({sem_n} of {tot} JD skills)",
             f"{sem_n}", ""],
        ]
        mt = Table(metrics, colWidths=[W*0.56, W*0.10, W*0.34])
        mt.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
            ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0), (-1,-1), 8),
            ("TEXTCOLOR",     (2,1), (2,-1), BLUE),
            ("FONTNAME",      (2,1), (2,-1), "Courier"),
            ("ALIGN",         (1,0), (1,-1), "CENTER"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
            ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ]))
        story.append(mt)
        story.append(Spacer(1, 3*mm))

        # Per-skill match grid
        story.append(Paragraph("Per-skill match detail", ST["h3"]))
        skill_details = match.get("skill_details", {})
        matched   = match.get("matched_skills", [])
        missing_sk= match.get("missing_skills", [])

        TYPE_LABEL = {
            "exact":   "Exact",
            "semantic":"Semantic",
            "alias":   "Alias",
            "missing": "Missing",
        }
        TYPE_COLOR = {
            "exact":   GREEN,
            "semantic":BLUE,
            "alias":   AMBER,
            "missing": RED,
        }

        detail_rows = [["JD Skill", "Match Type", "How it matched"]]
        for sk, meta in skill_details.items():
            mt_type = meta.get("match_type", "missing")
            c = TYPE_COLOR.get(mt_type, GRAY_600)
            detail_rows.append([
                sk,
                TYPE_LABEL.get(mt_type, mt_type),
                meta.get("explanation", "")[:80],
            ])

        dt = Table(detail_rows, colWidths=[W*0.20, W*0.13, W*0.67])
        dt_style = [
            ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
            ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0), (-1,-1), 8),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
            ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ]
        for i, (sk, meta) in enumerate(skill_details.items(), 1):
            mt_type = meta.get("match_type", "missing")
            c = TYPE_COLOR.get(mt_type, GRAY_600)
            dt_style.append(("TEXTCOLOR", (1, i), (1, i), c))
            dt_style.append(("FONTNAME",  (1, i), (1, i), "Helvetica-Bold"))
        dt.setStyle(TableStyle(dt_style))
        story.append(dt)

        # ── Skill gap & learning path ──────────────────────────────────────
        if gap:
            story.append(Spacer(1, 4*mm))
            story.append(Paragraph(
                "Skill Gap  ·  Learning Path", ST["h2"]
            ))
            gap_rows = [["Missing Skill", "Priority", "Learning Resource"]]
            for item in gap[:8]:
                gap_rows.append([
                    item["skill"],
                    item["priority_label"],
                    item["resource"][:70] + ("…" if len(item["resource"]) > 70 else ""),
                ])
            gt = Table(gap_rows, colWidths=[W*0.20, W*0.12, W*0.68])
            g_style = [
                ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
                ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
                ("FONTSIZE",      (0,0), (-1,-1), 8),
                ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
                ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
                ("TOPPADDING",    (0,0), (-1,-1), 3),
                ("BOTTOMPADDING", (0,0), (-1,-1), 3),
                ("LEFTPADDING",   (0,0), (-1,-1), 6),
            ]
            for i, item in enumerate(gap[:8], 1):
                c, _ = _priority_color(item["priority_label"])
                g_style.append(("TEXTCOLOR", (1,i), (1,i), c))
                g_style.append(("FONTNAME",  (1,i), (1,i), "Helvetica-Bold"))
            gt.setStyle(TableStyle(g_style))
            story.append(gt)

    # ══════════════════════════════════════════════════════════════════════════
    # 5. RESUME QUALITY
    # ══════════════════════════════════════════════════════════════════════════
    story.append(_divider(W))
    story.append(Paragraph("Resume Quality  ·  Dimension Breakdown", ST["h2"]))

    q_breakdown = quality.get("breakdown", {})
    if q_breakdown:
        q_rows = [["Dimension", "Score", "Max", "Bar"]]
        maxes = {"Section Completeness": 30, "Skill Depth": 35,
                 "Resume Length": 20, "Skill Diversity": 15}
        for dim, val in q_breakdown.items():
            mx = maxes.get(dim, 100)
            pct = int(val / mx * 100)
            q_rows.append([dim, str(val), f"/{mx}", _text_bar(pct, 16)])
        qt = Table(q_rows, colWidths=[W*0.42, W*0.08, W*0.06, W*0.44])
        qt.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
            ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0), (-1,-1), 8),
            ("TEXTCOLOR",     (3,1), (3,-1), BLUE),
            ("FONTNAME",      (3,1), (3,-1), "Courier"),
            ("ALIGN",         (1,0), (2,-1), "CENTER"),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
            ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
            ("TOPPADDING",    (0,0), (-1,-1), 3),
            ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ]))
        story.append(qt)
        story.append(Spacer(1, 3*mm))

    # Section checklist
    story.append(Paragraph("Resume Section Checklist", ST["h3"]))
    sec_rows = [["Section", "Status"]]
    for sec, present in sections.items():
        sec_rows.append([sec, "Present" if present else "Missing"])
    st_tbl = Table(sec_rows, colWidths=[W*0.7, W*0.3])
    st_style = [
        ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("ALIGN",         (1,0), (1,-1), "CENTER"),
        ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
    ]
    for i, (sec, present) in enumerate(sections.items(), 1):
        c = GREEN if present else RED
        st_style += [
            ("TEXTCOLOR", (1,i), (1,i), c),
            ("FONTNAME",  (1,i), (1,i), "Helvetica-Bold"),
        ]
    st_tbl.setStyle(TableStyle(st_style))
    story.append(st_tbl)

    # ══════════════════════════════════════════════════════════════════════════
    # 6. RECOMMENDATIONS
    # ══════════════════════════════════════════════════════════════════════════
    if recs:
        story.append(_divider(W))
        story.append(Paragraph("Improvement Recommendations", ST["h2"]))
        for rec in recs:
            c, _ = _priority_color(rec.get("priority", "Low"))
            rows = [
                [Paragraph(
                    f"[{rec['priority'].upper()}]  {rec['category']}",
                    ParagraphStyle("rp", parent=ST["label"], textColor=c)
                 ),
                 Paragraph(rec["suggestion"], ST["body"])],
                [Paragraph("", ST["small"]),
                 Paragraph(f"Why: {rec['why']}", ST["small"])],
            ]
            rt = Table(rows, colWidths=[W*0.17, W*0.83])
            rt.setStyle(TableStyle([
                ("LEFTPADDING",   (0,0), (-1,-1), 4),
                ("TOPPADDING",    (0,0), (-1,-1), 2),
                ("BOTTOMPADDING", (0,0), (-1,-1), 1),
                ("VALIGN",        (0,0), (-1,-1), "TOP"),
            ]))
            story.append(KeepTogether(rt))
            story.append(Spacer(1, 1*mm))

    # ══════════════════════════════════════════════════════════════════════════
    # 7. PIPELINE TRANSPARENCY
    # ══════════════════════════════════════════════════════════════════════════
    story.append(_divider(W))
    story.append(Paragraph("NLP & ML Pipeline", ST["h2"]))

    pipeline = [
        ["Component", "Method", "Purpose"],
        ["Skill extraction",
         "spaCy EntityRuler + regex fallback",
         "Identifies 80+ canonical skills and 200+ aliases from resume text"],
        ["Concept expansion",
         "Ontology synonym map (bidirectional)",
         "Bridges vocabulary gaps: 'React' → 'frontend, SPA, UI development'"],
        ["Semantic similarity",
         "TF-IDF (1–2 grams, sublinear TF) · cosine distance",
         "Measures document-level alignment between resume and JD"],
        ["Role prediction",
         "LR (60%) + RF (40%) ensemble · TF-IDF 1–3 grams",
         "Trained on 80+ resume snippets across 12 role classes"],
        ["Explainability",
         "LR coefficient inspection · match-type annotations",
         "Every prediction and match carries a human-readable rationale"],
        ["PDF reporting",
         "ReportLab Platypus",
         "Structured downloadable report with gap analysis and learning path"],
    ]
    pt = Table(pipeline, colWidths=[W*0.22, W*0.26, W*0.52])
    pt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), GRAY_50),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [WHITE, GRAY_50]),
        ("GRID",          (0,0), (-1,-1), 0.25, GRAY_200),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
    ]))
    story.append(pt)

    # ── Footer ─────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 6*mm))
    story.append(_divider(W))
    story.append(Paragraph(
        "spaCy EntityRuler  ·  TF-IDF cosine similarity  ·  "
        "Logistic Regression  ·  Random Forest  ·  ReportLab",
        ST["footer"],
    ))

    doc.build(story)
    return buf.getvalue()
