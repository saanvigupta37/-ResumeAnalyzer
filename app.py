"""
Resume Intelligence Platform — Redesigned UI
Preserves ALL existing NLP, ML, and backend logic.
New: Premium SaaS design system inspired by Linear, Vercel, Stripe.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from core import (
    analyze_resume_only, analyze_with_jd,
    extract_text_from_pdf, generate_pdf_report,
)

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeAnalyzer",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Design System CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300;0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700;0,14..32,800;1,14..32,400&display=swap');

/* ── Reset & Base ─────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

/* Prevent Streamlit's white text from bleeding into custom HTML */
.stMarkdown, .stMarkdown p, .stMarkdown span,
.element-container .stMarkdown div,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] div {
  color: #374151;
}

.stApp {
  background: #f8f9fb;
}

#MainMenu, footer, header, .stDeployButton,
[data-testid="stDecoration"],
[data-testid="stToolbar"],
.viewerBadge_container__1QSob { display: none !important; }

/* ── Token System ────────────────────────────────────────────────────────
   Colors
   --ink-900: #0a0e1a   deepest text
   --ink-700: #1e2433   headings
   --ink-500: #374151   body
   --ink-300: #6b7280   secondary
   --ink-200: #9ca3af   muted
   --ink-100: #d1d5db   borders
   --ink-50:  #f3f4f6   subtle bg
   --ink-20:  #f9fafb   surface
   --blue-600: #2563eb  primary action
   --blue-50:  #eff6ff  tinted bg
   --green-600: #16a34a success
   --amber-600: #d97706 warning
   --red-600:   #dc2626 danger
────────────────────────────────────────────────────────────────────────── */

/* ── Layout Shell ──────────────────────────────────────────────────────── */
.block-container {
  max-width: 1280px !important;
  padding: 0 24px !important;
}

/* ── TOP NAV ─────────────────────────────────────────────────────────── */
.topnav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 18px 0 16px;
  border-bottom: 1px solid #e5e7eb;
  margin-bottom: 0;
}
.topnav-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}
.topnav-icon {
  width: 32px; height: 32px;
  background: #0a0e1a;
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 16px; color: white;
  flex-shrink: 0;
}
.topnav-name {
  font-size: 16px; font-weight: 700; color: #0a0e1a;
  letter-spacing: -0.03em;
}
.topnav-name span { color: #2563eb; }
.topnav-pills {
  display: flex; gap: 6px; align-items: center;
}
.topnav-pill {
  font-size: 11px; font-weight: 500; color: #6b7280;
  background: #f3f4f6; border: 1px solid #e5e7eb;
  border-radius: 99px; padding: 3px 10px;
  letter-spacing: 0;
}

/* ── HERO ────────────────────────────────────────────────────────────── */
.hero-wrap {
  padding: 40px 0 32px;
  border-bottom: 1px solid #e5e7eb;
  margin-bottom: 32px;
}
.hero-eyebrow {
  display: inline-flex; align-items: center; gap: 6px;
  background: #eff6ff; color: #1d4ed8;
  font-size: 11px; font-weight: 600; letter-spacing: 0.05em;
  text-transform: uppercase; padding: 4px 12px;
  border-radius: 99px; margin-bottom: 18px;
  border: 1px solid #bfdbfe;
}
.hero-eyebrow::before {
  content: '';
  width: 6px; height: 6px;
  background: #2563eb; border-radius: 50%;
  display: inline-block;
}
.hero-title {
  font-size: 44px; font-weight: 800; color: #0a0e1a;
  letter-spacing: -0.04em; line-height: 1.1;
  margin: 0 0 14px;
}
.hero-title em {
  font-style: normal; color: #2563eb;
}
.hero-desc {
  font-size: 16px; color: #6b7280;
  line-height: 1.7; margin: 0;
  max-width: 480px;
}

/* ── METRIC CARDS ────────────────────────────────────────────────────── */
.metrics-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-bottom: 28px;
}
.metric-card {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 20px 20px 18px;
  position: relative;
  overflow: hidden;
  transition: box-shadow 0.15s, border-color 0.15s;
}
.metric-card:hover {
  box-shadow: 0 4px 16px rgba(0,0,0,0.06);
  border-color: #d1d5db;
}
.metric-card::before {
  content: '';
  position: absolute; top: 0; left: 0;
  width: 100%; height: 3px;
  background: var(--accent, #e5e7eb);
}
.metric-card.green::before { --accent: #16a34a; }
.metric-card.blue::before  { --accent: #2563eb; }
.metric-card.amber::before { --accent: #d97706; }
.metric-card.red::before   { --accent: #dc2626; }
.metric-card.purple::before{ --accent: #7c3aed; }

.metric-label {
  font-size: 11px; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.07em;
  color: #9ca3af; margin-bottom: 6px;
}
.metric-value {
  font-size: 34px; font-weight: 800;
  letter-spacing: -0.04em; color: #0a0e1a;
  line-height: 1; margin-bottom: 6px;
}
.metric-value.green  { color: #16a34a; }
.metric-value.blue   { color: #2563eb; }
.metric-value.amber  { color: #d97706; }
.metric-value.red    { color: #dc2626; }
.metric-value.purple { color: #7c3aed; }
.metric-value.role   { font-size: 17px; font-weight: 700; color: #0a0e1a; line-height: 1.3; }
.metric-sub {
  font-size: 12px; color: #9ca3af; font-weight: 400;
}

/* ── UPLOAD PANEL (left column) ────────────────────────────────────── */
.panel-heading {
  font-size: 13px; font-weight: 700; color: #0a0e1a;
  letter-spacing: -0.01em; margin-bottom: 6px;
}
.panel-sub {
  font-size: 12px; color: #9ca3af; margin-bottom: 10px;
}
.divider {
  border: none; border-top: 1px solid #e5e7eb;
  margin: 20px 0;
}

/* File uploader */
[data-testid="stFileUploader"] {
  background: white;
  border: 2px dashed #e5e7eb;
  border-radius: 12px;
  padding: 4px;
  transition: border-color 0.15s;
}
[data-testid="stFileUploader"]:hover,
[data-testid="stFileUploader"]:focus-within {
  border-color: #2563eb;
}
[data-testid="stFileUploaderDropzone"] {
  background: transparent !important;
  padding: 16px !important;
}
[data-testid="stFileUploaderDropzoneInput"] + div {
  font-size: 13px !important;
}
/* Override the black Upload button inside the dropzone */
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploader"] button {
  background: white !important;
  color: #0a0e1a !important;
  border: 1.5px solid #d1d5db !important;
  border-radius: 8px !important;
}
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploader"] button:hover {
  background: #f3f4f6 !important;
  border-color: #9ca3af !important;
}

/* Text area */
.stTextArea textarea {
  background: white !important;
  border: 1.5px solid #e5e7eb !important;
  border-radius: 10px !important;
  font-size: 13px !important;
  color: #374151 !important;
  line-height: 1.6 !important;
  padding: 12px !important;
  font-family: 'Inter', sans-serif !important;
  resize: vertical;
}
.stTextArea textarea:focus {
  border-color: #2563eb !important;
  box-shadow: 0 0 0 3px rgba(37,99,235,0.10) !important;
  outline: none !important;
}
.stTextArea textarea::placeholder { color: #c4c9d4 !important; }

/* Buttons */
.stButton > button {
  background: white !important;
  color: #0a0e1a !important;
  border: 1.5px solid #d1d5db !important;
  border-radius: 10px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  padding: 11px 22px !important;
  letter-spacing: -0.01em !important;
  width: 100% !important;
  transition: background 0.15s, border-color 0.15s, transform 0.1s !important;
}
.stButton > button:hover {
  background: #f3f4f6 !important;
  border-color: #9ca3af !important;
  transform: translateY(-1px) !important;
}
.stButton > button:active {
  transform: translateY(0) !important;
}
.stDownloadButton > button {
  background: white !important;
  color: #0a0e1a !important;
  border: 1.5px solid #e5e7eb !important;
  border-radius: 10px !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  padding: 10px 22px !important;
  width: 100% !important;
  transition: background 0.15s, border-color 0.15s !important;
}
.stDownloadButton > button:hover {
  background: #f9fafb !important;
  border-color: #d1d5db !important;
}

/* ── HOW IT WORKS (left panel collapsible) ─────────────────────────── */
.how-card {
  background: #f9fafb;
  border: 1px solid #e5e7eb;
  border-radius: 10px;
  padding: 14px 16px;
}
.how-step {
  display: flex; gap: 10px; align-items: flex-start;
  padding: 8px 0;
  border-bottom: 1px solid #f0f1f3;
  font-size: 13px;
}
.how-step:last-child { border-bottom: none; padding-bottom: 0; }
.how-num {
  width: 20px; height: 20px;
  background: #0a0e1a; color: white;
  border-radius: 50%; font-size: 10px; font-weight: 700;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0; margin-top: 1px;
}
.how-text { line-height: 1.5; }
.how-text b { color: #0a0e1a; font-weight: 600; display: block; margin-bottom: 1px; }
.how-text span { color: #6b7280; font-size: 12px; }

/* ── TABS ───────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  gap: 0 !important;
  border-bottom: 1.5px solid #e5e7eb !important;
  background: transparent !important;
  margin-bottom: 24px !important;
}
.stTabs [data-baseweb="tab"] {
  font-size: 13px !important;
  font-weight: 500 !important;
  color: #4b5563 !important;
  padding: 10px 18px !important;
  border-bottom: 2px solid transparent !important;
  background: transparent !important;
  border-radius: 0 !important;
  margin-bottom: -1.5px !important;
  transition: color 0.1s !important;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span,
.stTabs [data-baseweb="tab"] div {
  color: inherit !important;
}
.stTabs [data-baseweb="tab"]:hover {
  color: #374151 !important;
}
.stTabs [aria-selected="true"] {
  color: #0a0e1a !important;
  font-weight: 700 !important;
  border-bottom-color: #0a0e1a !important;
}
.stTabs [data-baseweb="tab-panel"] {
  padding: 0 !important;
}

/* ── SECTION HEADINGS ───────────────────────────────────────────────── */
.sh {
  font-size: 15px; font-weight: 700; color: #0a0e1a;
  letter-spacing: -0.02em; margin-bottom: 14px;
}
.sh .sh-meta {
  font-size: 12px; font-weight: 400; color: #9ca3af;
  margin-left: 8px;
}
.rule { border: none; border-top: 1px solid #e5e7eb; margin: 24px 0; }

/* Ensure all headings inside Streamlit containers are visible */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
  color: #0a0e1a !important;
}

/* Analysis results heading (Streamlit auto-generates this) */
.stApp [data-testid="column"] h2,
.stApp [data-testid="column"] h3,
.element-container h2,
.element-container h3 {
  color: #0a0e1a !important;
}

/* ── SKILL ACCORDION CARDS ──────────────────────────────────────────── */
.stExpander {
  background: white !important;
  border: 1px solid #e5e7eb !important;
  border-radius: 10px !important;
  margin-bottom: 8px !important;
  overflow: hidden !important;
}
.stExpander:hover { border-color: #d1d5db !important; }
[data-testid="stExpanderToggleIcon"] { display: none !important; }

/* Expander header — cover both old and new Streamlit DOM shapes */
.streamlit-expanderHeader,
[data-testid="stExpander"] > details > summary,
[data-testid="stExpander"] > details > summary > div,
[data-testid="stExpander"] summary,
[data-testid="stExpanderHeader"],
[data-testid="stExpanderHeader"] > div,
[data-testid="stExpanderHeader"] p {
  background: white !important;
  padding: 14px 16px !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  color: #0a0e1a !important;
  border-radius: 10px !important;
}
.streamlit-expanderHeader:hover,
[data-testid="stExpander"] > details > summary:hover,
[data-testid="stExpanderHeader"]:hover {
  background: #f9fafb !important;
}
.streamlit-expanderContent,
[data-testid="stExpanderDetails"],
[data-testid="stExpander"] > details > div {
  background: white !important;
  border-top: 1px solid #f0f1f3 !important;
  padding: 16px !important;
}

/* ── SKILL CHIPS ────────────────────────────────────────────────────── */
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  display: inline-flex; align-items: center;
  font-size: 13px; font-weight: 500;
  padding: 5px 12px; border-radius: 99px;
  border: 1.5px solid #c9cdd4;
  background: #f0f2f5; color: #1e2433 !important;
  transition: background 0.12s, border-color 0.12s;
  cursor: default;
}
.chip:hover { background: #e8eaed; border-color: #b0b5be; }
.chip.exact   { background: #eff6ff; color: #1d4ed8 !important; border-color: #bfdbfe; }
.chip.semantic{ background: #f0fdf4; color: #15803d !important; border-color: #bbf7d0; }
.chip.alias   { background: #fffbeb; color: #b45309 !important; border-color: #fde68a; }
.chip.missing { background: #fef2f2; color: #b91c1c !important; border-color: #fecaca; }
.chip.rec     { background: #f5f3ff; color: #6d28d9 !important; border-color: #ddd6fe; font-weight: 600; }
.chip.freq { font-size: 10px; margin-left: 4px; opacity: 0.6; }

/* ── SCORE BARS ─────────────────────────────────────────────────────── */
.bar-wrap { margin-bottom: 14px; }
.bar-hd { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px; }
.bar-name { font-size: 14px; font-weight: 500; color: #1e2433; }
.bar-val  { font-size: 13px; font-weight: 700; color: #374151; font-variant-numeric: tabular-nums; }
.bar-track { height: 6px; background: #f0f1f3; border-radius: 99px; overflow: hidden; }
.bar-fill  { height: 6px; border-radius: 99px; transition: width 0.6s ease; }
.bar-fill.green  { background: #16a34a; }
.bar-fill.blue   { background: #2563eb; }
.bar-fill.amber  { background: #d97706; }
.bar-fill.red    { background: #dc2626; }
.bar-fill.purple { background: #7c3aed; }
.bar-note { font-size: 11px; color: #9ca3af; margin-top: 4px; }

/* ── EXPLAIN BOX ────────────────────────────────────────────────────── */
.explain {
  background: #f9fafb;
  border: 1px solid #e5e7eb;
  border-left: 3px solid #2563eb;
  border-radius: 0 10px 10px 0;
  padding: 14px 18px;
  font-size: 14px; color: #374151; line-height: 1.7;
  margin-bottom: 20px;
}
.explain b { color: #0a0e1a; }

/* ── AGREEMENT BADGE ────────────────────────────────────────────────── */
.agree-badge {
  display: inline-flex; align-items: center; gap: 7px;
  border-radius: 8px; padding: 8px 14px;
  font-size: 13px; font-weight: 600; margin-bottom: 18px;
}
.agree-badge.agree    { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
.agree-badge.disagree { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }

/* ── RECOMMENDATIONS ────────────────────────────────────────────────── */
.rec-hero {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 20px 22px;
  margin-bottom: 16px;
}
.rec-hero-label {
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: #9ca3af; margin-bottom: 8px;
}
.rec-hero-title {
  font-size: 18px; font-weight: 700; color: #0a0e1a;
  margin-bottom: 12px; letter-spacing: -0.02em;
}
.rec-hero-chips { display: flex; flex-wrap: wrap; gap: 6px; }

.rec-card {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 8px;
  border-left: 3px solid #e5e7eb;
  transition: box-shadow 0.12s;
}
.rec-card:hover { box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
.rec-card.high   { border-left-color: #dc2626; }
.rec-card.medium { border-left-color: #d97706; }
.rec-card.low    { border-left-color: #16a34a; }
.rec-prio {
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: #9ca3af; margin-bottom: 4px;
}
.rec-prio.high   { color: #dc2626; }
.rec-prio.medium { color: #d97706; }
.rec-prio.low    { color: #16a34a; }
.rec-text { font-size: 14px; font-weight: 600; color: #0a0e1a; line-height: 1.5; }
.rec-why  { font-size: 13px; color: #6b7280; margin-top: 5px; line-height: 1.5; }

/* ── GAP CARDS ──────────────────────────────────────────────────────── */
.gap-card {
  background: white; border: 1px solid #e5e7eb;
  border-radius: 10px; padding: 14px 16px; margin-bottom: 8px;
}
.gap-hd { display: flex; align-items: center; justify-content: space-between; margin-bottom: 5px; }
.gap-skill { font-size: 15px; font-weight: 700; color: #0a0e1a; }
.gap-prio  { font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 99px; }
.gap-prio.high   { background: #fef2f2; color: #dc2626; }
.gap-prio.medium { background: #fffbeb; color: #d97706; }
.gap-prio.low    { background: #f0fdf4; color: #16a34a; }
.gap-res { font-size: 13px; color: #6b7280; }

/* ── MATCH LEGEND ───────────────────────────────────────────────────── */
.legend {
  display: flex; flex-wrap: wrap; gap: 12px;
  margin-bottom: 16px;
}
.legend-item {
  display: flex; align-items: center; gap: 6px;
  font-size: 12px; color: #6b7280;
}
.legend-dot {
  width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
}

/* ── SEC ROW (section checklist) ────────────────────────────────────── */
.sec-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 0; border-bottom: 1px solid #f3f4f6;
  font-size: 14px; color: #374151;
}
.sec-row:last-child { border-bottom: none; }
.badge {
  font-size: 11px; font-weight: 600;
  padding: 3px 9px; border-radius: 99px;
}
.badge.present { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
.badge.missing { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }

/* ── TECH ITEMS ─────────────────────────────────────────────────────── */
.tech-item {
  background: white; border: 1px solid #e5e7eb;
  border-radius: 10px; padding: 16px 18px; margin-bottom: 8px;
}
.tech-hd { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
.tech-name { font-size: 15px; font-weight: 700; color: #0a0e1a; }
.tech-tag {
  font-size: 11px; font-weight: 600; background: #eff6ff;
  color: #1d4ed8; padding: 3px 9px; border-radius: 4px;
}
.tech-desc { font-size: 13px; color: #6b7280; line-height: 1.6; }
.tech-file {
  font-size: 11px; color: #2563eb; margin-top: 6px;
  font-family: 'JetBrains Mono', 'Fira Code', monospace;
}

/* ── EMPTY STATE ────────────────────────────────────────────────────── */
.empty {
  text-align: center; padding: 64px 32px;
  background: white; border: 1px solid #e5e7eb;
  border-radius: 16px;
}
.empty-icon { font-size: 40px; color: #e5e7eb; margin-bottom: 16px; }
.empty-title { font-size: 18px; font-weight: 700; color: #0a0e1a; margin-bottom: 8px; }
.empty-desc { font-size: 14px; color: #9ca3af; line-height: 1.7; max-width: 300px; margin: 0 auto; }

/* ── ROADMAP SECTION ────────────────────────────────────────────────── */
.roadmap-card {
  background: white;
  border: 1px solid #e5e7eb;
  border-radius: 12px; padding: 20px 22px; margin-top: 16px;
}
.roadmap-label {
  font-size: 10px; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; color: #9ca3af;
  margin-bottom: 8px;
}
.roadmap-title { font-size: 16px; font-weight: 700; color: #0a0e1a; margin-bottom: 12px; }
.roadmap-steps { display: flex; flex-direction: column; gap: 8px; }
.roadmap-step {
  display: flex; align-items: center; gap: 10px;
  font-size: 13px; color: #374151;
}
.roadmap-step-num {
  width: 22px; height: 22px; border-radius: 50%;
  background: #e5e7eb;
  font-size: 10px; font-weight: 700; color: #374151;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}

/* ── QUALITY BAR ────────────────────────────────────────────────────── */
.q-bar-wrap { margin-bottom: 10px; }
.q-bar-hd { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }
.q-bar-name { font-weight: 500; color: #374151; }
.q-bar-pts  { color: #9ca3af; font-size: 12px; }
.q-track { height: 8px; background: #f0f1f3; border-radius: 99px; overflow: hidden; }
.q-fill  { height: 8px; border-radius: 99px; background: #2563eb; }

/* ── SPINNER ───────────────────────────────────────────────────────── */
.stSpinner > div { border-color: #2563eb transparent transparent transparent !important; }

/* ── Responsive ─────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .hero-title { font-size: 32px; }
  .topnav-pills { display: none; }
  .block-container { padding: 0 16px !important; }
}

/* ── Global contrast safety net ────────────────────────────────────── */
/* Prevents Streamlit's white or transparent color from bleeding into
   custom HTML rendered via st.markdown(unsafe_allow_html=True).
   Only targets our custom component classes — does not override
   Streamlit's own UI elements. */
.how-card, .how-text, .how-text b, .how-text span,
.tech-item, .tech-name, .tech-desc, .tech-file, .tech-tag,
.metric-card, .metric-label, .metric-value, .metric-sub,
.rec-card, .rec-text, .rec-why, .rec-prio,
.rec-hero, .rec-hero-label, .rec-hero-title,
.gap-card, .gap-skill, .gap-res,
.bar-name, .bar-val, .bar-note,
.q-bar-name, .q-bar-pts,
.sec-row, .badge,
.legend-item,
.explain,
.sh, .sh .sh-meta,
.empty-title, .empty-desc,
.agree-badge {
  /* All inheritable color set explicitly — individual rules above take precedence */
  color: inherit;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def cc(score: int) -> str:
    return "green" if score >= 75 else "amber" if score >= 50 else "red"

def chips_html(items, variant=""):
    if not items:
        return '<span style="font-size:13px;color:#9ca3af;">None detected</span>'
    inner = "".join(f'<span class="chip {variant}">{s}</span>' for s in items)
    return f'<div class="chips">{inner}</div>'

def bar_html(name, score, color=None, note=""):
    c = color or cc(score)
    note_html = f'<div class="bar-note">{note}</div>' if note else ""
    return f"""
    <div class="bar-wrap">
      <div class="bar-hd">
        <span class="bar-name">{name}</span>
        <span class="bar-val">{score}%</span>
      </div>
      <div class="bar-track"><div class="bar-fill {c}" style="width:{score}%"></div></div>
      {note_html}
    </div>"""


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in [("analysis", None), ("resume_text", "")]:
    if k not in st.session_state:
        st.session_state[k] = v


# ── TOP NAV ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topnav">
  <div class="topnav-brand">
    <div class="topnav-icon">◈</div>
    <span class="topnav-name">Resume<span>Analyzer</span></span>
  </div>
  <div class="topnav-pills">
    <span class="topnav-pill">NLP</span>
    <span class="topnav-pill">Semantic Matching</span>
    <span class="topnav-pill">ML Role Prediction</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── HERO ──────────────────────────────────────────────────────────────────────
hero_col, _ = st.columns([3, 1])
with hero_col:
    st.markdown("""
    <div class="hero-wrap">
      <div class="hero-eyebrow">Resume Intelligence Platform</div>
      <h1 class="hero-title">Resume analysis, <em>simplified.</em></h1>
      <p class="hero-desc">Upload a resume, compare it against a job description,
      surface skill gaps, and get actionable recommendations.
      Built on real NLP and machine learning — not keyword counting.</p>
    </div>
    """, unsafe_allow_html=True)


# ── LAYOUT ───────────────────────────────────────────────────────────────────
left, right = st.columns([5, 9], gap="large")


# ── LEFT: INPUTS ─────────────────────────────────────────────────────────────
with left:
    st.markdown('<p class="panel-heading">Resume <span style="font-size:11px;font-weight:400;color:#9ca3af;">PDF only</span></p>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Resume PDF", type=["pdf"], label_visibility="collapsed")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown('<p class="panel-heading">Job Description <span style="font-size:11px;font-weight:400;color:#9ca3af;">Optional — enables gap analysis</span></p>', unsafe_allow_html=True)
    jd_input = st.text_area(
        "JD", height=150, label_visibility="collapsed",
        placeholder="Paste a job description to see skill match scores, gaps, and a targeted learning path…",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("Analyze Resume →", use_container_width=True)

    if st.session_state.analysis:
        pdf_bytes = generate_pdf_report(st.session_state.analysis)
        st.download_button(
            "↓ Download PDF Report",
            data=pdf_bytes,
            file_name="resume_analysis.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    with st.expander("How it works"):
        st.markdown("""
        <div class="how-card">
          <div class="how-step">
            <div class="how-num">1</div>
            <div class="how-text">
              <b>Text extraction</b>
              <span>pdfplumber pulls raw text from every PDF page.</span>
            </div>
          </div>
          <div class="how-step">
            <div class="how-num">2</div>
            <div class="how-text">
              <b>Skill extraction</b>
              <span>spaCy EntityRuler matches 80+ skills and 200+ aliases via NLP patterns.</span>
            </div>
          </div>
          <div class="how-step">
            <div class="how-num">3</div>
            <div class="how-text">
              <b>Role prediction</b>
              <span>TF-IDF (1–3 grams) → LR + RF ensemble → calibrated probability distribution.</span>
            </div>
          </div>
          <div class="how-step">
            <div class="how-num">4</div>
            <div class="how-text">
              <b>Semantic matching</b>
              <span>Concept expansion bridges vocab gaps; TF-IDF cosine measures alignment.</span>
            </div>
          </div>
          <div class="how-step">
            <div class="how-num">5</div>
            <div class="how-text">
              <b>Gap analysis</b>
              <span>Missing skills ranked by role-specific criticality with learning resources.</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ── TRIGGER ANALYSIS ─────────────────────────────────────────────────────────
if run:
    if not uploaded:
        with right:
            st.warning("Upload a PDF resume to begin.")
    else:
        with right:
            with st.spinner("Running NLP pipeline…"):
                resume_text = extract_text_from_pdf(uploaded)
                if not resume_text or len(resume_text.strip()) < 40:
                    st.error("Could not extract text from this PDF. Use a text-based PDF rather than a scanned image.")
                    st.stop()
                st.session_state.resume_text = resume_text
                has_jd = bool(jd_input and len(jd_input.strip()) > 30)
                st.session_state.analysis = (
                    analyze_with_jd(resume_text, jd_input)
                    if has_jd else
                    analyze_resume_only(resume_text)
                )


# ── RIGHT: RESULTS ────────────────────────────────────────────────────────────
with right:
    A = st.session_state.analysis

    if A is None:
        st.markdown("""
        <div class="empty">
          <div class="empty-icon">◈</div>
          <div class="empty-title">No analysis yet</div>
          <div class="empty-desc">Upload a resume on the left and click <strong>Analyze Resume</strong>.
          Add a job description for targeted skill gap analysis.</div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # ── Unpack ────────────────────────────────────────────────────────────
    pred      = A["prediction"]
    quality   = A["quality"]
    skills    = A["skills"]
    skill_cat = A["skill_by_category"]
    skill_det = A["skill_details"]
    sections  = A["sections"]
    recs      = A["recommendations"]
    top_role  = A["top_role"]
    has_jd    = A["has_jd"]
    match     = A.get("match", {})
    gap       = A.get("gap_analysis", [])
    q_score   = quality["score"]
    conf      = pred["confidence"]

    # ── METRIC CARDS ROW ─────────────────────────────────────────────────
    if has_jd:
        mc1, mc2, mc3, mc4 = st.columns(4)
    else:
        mc1, mc2, mc3 = st.columns(3)

    q_color = cc(q_score)
    with mc1:
        st.markdown(f"""
        <div class="metric-card {q_color}">
          <div class="metric-label">Resume Quality</div>
          <div class="metric-value {q_color}">{q_score}</div>
          <div class="metric-sub">out of 100</div>
        </div>""", unsafe_allow_html=True)

    with mc2:
        st.markdown(f"""
        <div class="metric-card blue">
          <div class="metric-label">Skills Detected</div>
          <div class="metric-value blue">{len(skills)}</div>
          <div class="metric-sub">via spaCy EntityRuler</div>
        </div>""", unsafe_allow_html=True)

    with mc3:
        st.markdown(f"""
        <div class="metric-card purple">
          <div class="metric-label">Predicted Role</div>
          <div class="metric-value role">{top_role}</div>
          <div class="metric-sub">{conf*100:.0f}% confidence · LR + RF</div>
        </div>""", unsafe_allow_html=True)

    if has_jd:
        ms = match["overall_score"]
        mc = cc(ms)
        with mc4:
            st.markdown(f"""
            <div class="metric-card {mc}">
              <div class="metric-label">JD Match</div>
              <div class="metric-value {mc}">{ms}%</div>
              <div class="metric-sub">semantic + skill score</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    # ── TABS ──────────────────────────────────────────────────────────────
    tab_labels = (
        ["Skill Match", "Skills", "Role Prediction", "Recommendations", "Pipeline"]
        if has_jd else
        ["Skills", "Role Prediction", "Recommendations", "Pipeline"]
    )
    tabs = st.tabs(tab_labels)
    ti = 0


    # ══════════════════════════════════════════════════════════════════════
    # TAB: Skill Match  (JD mode only)
    # ══════════════════════════════════════════════════════════════════════
    if has_jd:
        _t = tabs[ti]; ti += 1
        with _t:
            sem_s   = match["semantic_similarity"]
            skill_s = match["skill_match_score"]
            ex_n    = match["exact_matches"]
            sem_n   = match["semantic_matches"]
            tot     = match["total_jd_skills"]
            overall = match["overall_score"]

            # Explainer
            st.markdown(f'<div class="explain">{match.get("explanation","")}</div>',
                        unsafe_allow_html=True)

            # Sub-score cards
            m1, m2, m3 = st.columns(3)
            oc = cc(overall)
            with m1:
                st.markdown(f"""
                <div class="metric-card {oc}">
                  <div class="metric-label">Overall Match</div>
                  <div class="metric-value {oc}">{overall}%</div>
                  <div class="metric-sub">weighted composite</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card blue">
                  <div class="metric-label">Semantic Similarity</div>
                  <div class="metric-value">{sem_s}%</div>
                  <div class="metric-sub">TF-IDF cosine distance</div>
                </div>""", unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card green">
                  <div class="metric-label">Skill Coverage</div>
                  <div class="metric-value">{skill_s}%</div>
                  <div class="metric-sub">{ex_n} exact · {sem_n} semantic</div>
                </div>""", unsafe_allow_html=True)

            st.markdown('<hr class="rule">', unsafe_allow_html=True)

            # Bars
            bc, _ = st.columns([3, 1])
            with bc:
                st.markdown('<div class="sh">Score Breakdown</div>', unsafe_allow_html=True)
                st.markdown(bar_html("Semantic text similarity (TF-IDF cosine)",
                    int(sem_s), note="Resume vs JD after concept expansion"), unsafe_allow_html=True)
                st.markdown(bar_html(f"Exact skill coverage ({ex_n}/{tot} JD skills)",
                    int(ex_n/max(tot,1)*100), color="green"), unsafe_allow_html=True)
                st.markdown(bar_html(f"Semantic skill coverage ({sem_n}/{tot} JD skills)",
                    int(sem_n/max(tot,1)*100), color="blue"), unsafe_allow_html=True)

            st.markdown('<hr class="rule">', unsafe_allow_html=True)

            # Legend + skills grid
            st.markdown("""
            <div class="legend">
              <div class="legend-item"><div class="legend-dot" style="background:#1d4ed8"></div>Exact match</div>
              <div class="legend-item"><div class="legend-dot" style="background:#15803d"></div>Semantic match</div>
              <div class="legend-item"><div class="legend-dot" style="background:#b45309"></div>Alias match</div>
              <div class="legend-item"><div class="legend-dot" style="background:#b91c1c"></div>Missing</div>
            </div>""", unsafe_allow_html=True)

            sdet = match.get("skill_details", {})
            m_col, miss_col = st.columns(2)

            with m_col:
                st.markdown('<div class="sh">Matched Skills</div>', unsafe_allow_html=True)
                exact_sk  = [s for s,v in sdet.items() if v["match_type"] == "exact"]
                sem_sk    = [s for s,v in sdet.items() if v["match_type"] == "semantic"]
                alias_sk  = [s for s,v in sdet.items() if v["match_type"] == "alias"]
                if exact_sk:
                    st.markdown('<div style="font-size:11px;color:#9ca3af;font-weight:600;text-transform:uppercase;margin-bottom:6px;">Exact</div>', unsafe_allow_html=True)
                    st.markdown(chips_html(exact_sk, "exact"), unsafe_allow_html=True)
                if sem_sk:
                    st.markdown('<div style="font-size:11px;color:#9ca3af;font-weight:600;text-transform:uppercase;margin:12px 0 6px;">Semantic</div>', unsafe_allow_html=True)
                    st.markdown(chips_html(sem_sk, "semantic"), unsafe_allow_html=True)
                if alias_sk:
                    st.markdown('<div style="font-size:11px;color:#9ca3af;font-weight:600;text-transform:uppercase;margin:12px 0 6px;">Alias</div>', unsafe_allow_html=True)
                    st.markdown(chips_html(alias_sk, "alias"), unsafe_allow_html=True)

            with miss_col:
                missing_sk = match.get("missing_skills", [])
                st.markdown('<div class="sh">Missing Skills</div>', unsafe_allow_html=True)
                st.markdown(chips_html(missing_sk, "missing"), unsafe_allow_html=True)

                if missing_sk:
                    st.markdown('<hr class="rule">', unsafe_allow_html=True)
                    st.markdown('<div class="sh">Why each skill is missing</div>', unsafe_allow_html=True)
                    for sk in missing_sk[:5]:
                        expl = sdet.get(sk, {}).get("explanation", "")
                        st.markdown(f"""
                        <div style="font-size:13px;color:#6b7280;padding:8px 0;border-bottom:1px solid #f3f4f6;">
                          <strong style="color:#0a0e1a;">{sk}</strong> — {expl}
                        </div>""", unsafe_allow_html=True)

            # Gap / Learning path
            if gap:
                st.markdown('<hr class="rule">', unsafe_allow_html=True)
                st.markdown('<div class="sh">Skill Gap · Learning Path</div>', unsafe_allow_html=True)
                for g in gap[:6]:
                    p = g["priority_label"]
                    pc = p.lower()
                    st.markdown(f"""
                    <div class="gap-card">
                      <div class="gap-hd">
                        <span class="gap-skill">{g['skill']}</span>
                        <span class="gap-prio {pc}">{p}</span>
                      </div>
                      <div class="gap-res">{g['resource']}</div>
                    </div>""", unsafe_allow_html=True)


    # ══════════════════════════════════════════════════════════════════════
    # TAB: Skills
    # ══════════════════════════════════════════════════════════════════════
    _t = tabs[ti]; ti += 1
    with _t:
        cat_order = ["Frontend", "Backend", "Database", "DevOps / Cloud",
                     "Data & ML", "Tools & Practices", "Other"]
        cat_icons = {
            "Frontend": "", "Backend": "", "Database": "",
            "DevOps / Cloud": "", "Data & ML": "",
            "Tools & Practices": "", "Other": "",
        }

        total_cats = len([c for c in cat_order if skill_cat.get(c)])
        st.markdown(
            f'<p style="font-size:14px;color:#6b7280;margin-bottom:20px;">'
            f'<strong style="color:#0a0e1a;">{len(skills)}</strong> skills across '
            f'<strong style="color:#0a0e1a;">{total_cats}</strong> categories · '
            f'extracted via spaCy EntityRuler</p>',
            unsafe_allow_html=True)

        for cat in cat_order:
            cat_skills = skill_cat.get(cat, [])
            if not cat_skills:
                continue
            icon = cat_icons.get(cat, "")
            with st.expander(f"{cat}  ·  {len(cat_skills)} skills",
                             expanded=(cat in ("Frontend", "Backend"))):
                pill_html = ""
                for s in sorted(cat_skills):
                    freq = skill_det.get(s, {}).get("frequency", 1)
                    freq_tag = f'<span class="chip freq">×{freq}</span>' if freq > 1 else ""
                    pill_html += f'<span class="chip">{s}{freq_tag}</span>'
                st.markdown(f'<div class="chips" style="margin-bottom:12px;">{pill_html}</div>',
                            unsafe_allow_html=True)
                # Semantic concepts
                shown = 0
                for s in sorted(cat_skills):
                    concepts = skill_det.get(s, {}).get("semantic_concepts", [])
                    if concepts:
                        if shown == 0:
                            st.markdown('<div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">Concept clusters</div>', unsafe_allow_html=True)
                        st.markdown(
                            f'<div style="font-size:12px;color:#9ca3af;padding:2px 0;">'
                            f'<span style="color:#374151;font-weight:500;">{s}</span> → '
                            + ", ".join(concepts[:4]) + "</div>",
                            unsafe_allow_html=True)
                        shown += 1

        miss_role = A.get("missing_from_role", [])
        if miss_role:
            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="sh">Missing for {top_role} '
                f'<span class="sh-meta">vs typical role requirements</span></div>',
                unsafe_allow_html=True)
            st.markdown(chips_html(miss_role, "missing"), unsafe_allow_html=True)


    # ══════════════════════════════════════════════════════════════════════
    # TAB: Role Prediction
    # ══════════════════════════════════════════════════════════════════════
    _t = tabs[ti]; ti += 1
    with _t:
        st.markdown(f'<div class="explain">{pred.get("explanation","")}</div>',
                    unsafe_allow_html=True)

        agree = pred.get("model_agreement", False)
        lr_p, rf_p = pred.get("lr_prediction", ""), pred.get("rf_prediction", "")
        if agree:
            badge_html = f'<div class="agree-badge agree">✓&nbsp;&nbsp;LR and RF agree — {top_role}</div>'
        else:
            badge_html = (f'<div class="agree-badge disagree">'
                          f'△&nbsp;&nbsp;Models disagree — LR: {lr_p} · RF: {rf_p}</div>')
        st.markdown(badge_html, unsafe_allow_html=True)

        st.markdown('<div class="sh">Role Probability Distribution</div>', unsafe_allow_html=True)
        for role, prob in pred.get("predictions", [])[:5]:
            pct = int(prob * 100)
            is_top = (role == top_role)
            color = "blue" if is_top else "purple"
            weight = "700" if is_top else "500"
            st.markdown(f"""
            <div class="bar-wrap">
              <div class="bar-hd">
                <span class="bar-name" style="font-weight:{weight};">{role}</span>
                <span class="bar-val">{pct}%</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill {'blue' if is_top else ''}" style="width:{pct}%;{'background:#e5e7eb' if not is_top else ''}"></div>
              </div>
            </div>""", unsafe_allow_html=True)

        feats = pred.get("top_features", [])
        if feats:
            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="sh">Key TF-IDF Features <span class="sh-meta">for {top_role}</span></div>',
                unsafe_allow_html=True)
            st.markdown(chips_html(feats), unsafe_allow_html=True)
            st.markdown('<p style="font-size:12px;color:#9ca3af;margin-top:8px;">Terms in your resume with highest LR coefficient weight for the predicted class.</p>',
                        unsafe_allow_html=True)

        reqs = A.get("requirements", {})
        if reqs:
            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            st.markdown(f'<div class="sh">Requirements for {top_role}</div>', unsafe_allow_html=True)
            for tier, label in [("essential","Essential"), ("strong","Strong"), ("bonus","Bonus")]:
                tier_skills = reqs.get(tier, [])
                if not tier_skills:
                    continue
                st.markdown(
                    f'<div style="font-size:11px;color:#9ca3af;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;margin:12px 0 8px;">{label}</div>',
                    unsafe_allow_html=True)
                p_html = "".join(
                    f'<span class="chip {"exact" if s in skills else "missing"}">{s}</span>'
                    for s in tier_skills
                )
                st.markdown(f'<div class="chips">{p_html}</div>', unsafe_allow_html=True)


    # ══════════════════════════════════════════════════════════════════════
    # TAB: Recommendations
    # ══════════════════════════════════════════════════════════════════════
    _t = tabs[ti]; ti += 1
    with _t:

        # Missing skills hero card
        miss_role = A.get("missing_from_role", [])
        if miss_role:
            chips_inner = "".join(f'<span class="chip rec">{s}</span>' for s in miss_role[:8])
            st.markdown(f"""
            <div class="rec-hero">
              <div class="rec-hero-label">Missing for {top_role}</div>
              <div class="rec-hero-title">Close these gaps to strengthen your profile</div>
              <div class="rec-hero-chips">{chips_inner}</div>
            </div>""", unsafe_allow_html=True)

            # Suggested roadmap
            roadmap_steps = miss_role[:4]
            steps_html = "".join(
                f'<div class="roadmap-step"><div class="roadmap-step-num">{i+1}</div>{s}</div>'
                for i, s in enumerate(roadmap_steps)
            )
            st.markdown(f"""
            <div class="roadmap-card">
              <div class="roadmap-label">Suggested Learning Roadmap</div>
              <div class="roadmap-title">Prioritized path to {top_role}</div>
              <div class="roadmap-steps">{steps_html}</div>
            </div>""", unsafe_allow_html=True)
            st.markdown('<hr class="rule">', unsafe_allow_html=True)

        # Quality breakdown
        q_bd = quality.get("breakdown", {})
        if q_bd:
            st.markdown('<div class="sh">Quality Score Breakdown</div>', unsafe_allow_html=True)
            maxes = {"Section Completeness": 30, "Skill Depth": 35,
                     "Resume Length": 20, "Skill Diversity": 15}
            for dim, val in q_bd.items():
                mx = maxes.get(dim, 100)
                pct = int(val / mx * 100)
                st.markdown(f"""
                <div class="q-bar-wrap">
                  <div class="q-bar-hd">
                    <span class="q-bar-name">{dim}</span>
                    <span class="q-bar-pts">{val} / {mx} pts</span>
                  </div>
                  <div class="q-track"><div class="q-fill" style="width:{pct}%;background:{'#16a34a' if pct>=75 else '#d97706' if pct>=50 else '#dc2626'};"></div></div>
                </div>""", unsafe_allow_html=True)
            st.markdown('<hr class="rule">', unsafe_allow_html=True)

        # Section checklist
        st.markdown('<div class="sh">Resume Sections</div>', unsafe_allow_html=True)
        for sec, present in sections.items():
            cls = "present" if present else "missing"
            lbl = "Present" if present else "Missing"
            st.markdown(f"""
            <div class="sec-row">
              <span>{sec}</span>
              <span class="badge {cls}">{lbl}</span>
            </div>""", unsafe_allow_html=True)

        # Recommendations list
        if recs:
            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="sh">Improvement Suggestions <span class="sh-meta">{len(recs)} items</span></div>',
                unsafe_allow_html=True)
            for r in recs:
                prio = r.get("priority", "Low")
                st.markdown(f"""
                <div class="rec-card {prio.lower()}">
                  <div class="rec-prio {prio.lower()}">{prio} · {r['category']}</div>
                  <div class="rec-text">{r['suggestion']}</div>
                  <div class="rec-why">{r['why']}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;
                 padding:16px 18px;font-size:14px;color:#15803d;font-weight:600;">
              ✓ Resume structure is solid. Focus on adding quantifiable impact to each bullet point.
            </div>""", unsafe_allow_html=True)


    # ══════════════════════════════════════════════════════════════════════
    # TAB: Pipeline (How It Works)
    # ══════════════════════════════════════════════════════════════════════
    _t = tabs[ti]; ti += 1
    with _t:
        st.markdown("""
        <p style="font-size:14px;color:#6b7280;line-height:1.7;margin-bottom:20px;">
          This platform uses real NLP and machine learning —
          no external AI APIs, no keyword counting, no ChatGPT wrapper.
          Every decision traces back to a specific algorithm and data source.
        </p>""", unsafe_allow_html=True)

        pipeline = [
            ("spaCy EntityRuler", "NLP · Skill Extraction",
             "A custom EntityRuler pipeline on spaCy's blank English model. "
             "Recognises 80+ canonical skills and 200+ surface aliases via "
             "linguistic pattern matching. Multi-word patterns ('CI/CD', "
             "'GitHub Actions') handled natively. Two-stage: EntityRuler "
             "first, regex fallback for hyphenated or version-suffixed forms.",
             "core/skill_extractor.py"),
            ("Semantic Concept Expansion", "NLP · Vocabulary Bridging",
             "A hand-crafted ontology maps each skill to a concept cluster "
             "(React → 'frontend, ui-development, SPA'). Before vectorisation, "
             "both the resume and JD are enriched with these tokens. This "
             "allows TF-IDF to measure alignment even when the two documents "
             "use completely different vocabulary for the same domain.",
             "core/semantic_matcher.py"),
            ("TF-IDF Cosine Similarity", "ML · Semantic Similarity",
             "After concept expansion, both documents are vectorised using "
             "TF-IDF with 1–2 word n-grams and sublinear TF scaling. "
             "Cosine similarity measures the angle between the two document "
             "vectors — a principled way to compare documents of different "
             "lengths without raw word-count bias.",
             "core/semantic_matcher.py"),
            ("Logistic Regression", "ML · Role Prediction",
             "Trained on 80+ labelled resume snippets across 12 role classes. "
             "Features: TF-IDF with 1–3 word n-grams (8k vocabulary). "
             "L2 regularisation prevents overfitting on the small corpus. "
             "LR is chosen as the primary model because its coefficient matrix "
             "is directly interpretable — top positive coefficients for each "
             "class identify the terms that most strongly signal that role.",
             "core/role_predictor.py"),
            ("Random Forest", "ML · Role Prediction",
             "120 decision trees, max depth 14. Captures non-linear feature "
             "interactions that logistic regression misses — e.g. the "
             "combination of 'kubernetes + terraform' is stronger evidence "
             "for DevOps than either alone. Combined with LR as a weighted "
             "ensemble: 60% LR + 40% RF. Both models run independently; "
             "agreement is reported as a calibration signal.",
             "core/role_predictor.py"),
            ("Explainability Layer", "Design · Transparency",
             "Every prediction and match result carries a human-readable "
             "explanation. For role prediction: which TF-IDF terms drove the "
             "decision. For skill matching: whether the match was exact, "
             "semantic (concept overlap), or alias (surface form). The goal "
             "is for every number on screen to be traceable to a specific "
             "algorithmic step.",
             "core/semantic_matcher.py · core/role_predictor.py"),
            ("PDF Report", "Output · ReportLab Platypus",
             "Downloadable report built with ReportLab's Platypus layout "
             "engine. Contains: role prediction distribution, skill inventory "
             "by category, per-skill match annotations, skill gap with "
             "learning resources, quality dimension breakdown, improvement "
             "recommendations, and a pipeline transparency table.",
             "core/report_generator.py"),
        ]

        for name, tag, desc, src in pipeline:
            st.markdown(f"""
            <div class="tech-item">
              <div class="tech-hd">
                <span class="tech-name">{name}</span>
                <span class="tech-tag">{tag}</span>
              </div>
              <div class="tech-desc">{desc}</div>
              <div class="tech-file">{src}</div>
            </div>""", unsafe_allow_html=True)