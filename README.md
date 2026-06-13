# Resume Intelligence Platform

A resume analysis platform built using NLP, semantic matching, and machine learning.
Not a keyword checker. Not a ChatGPT wrapper. Not a SaaS landing page.

A focused engineering project that applies real NLP and ML techniques to a practical problem:
helping candidates understand how well their resume matches a target role and what to improve.

---

## What it does

Upload a resume (PDF). Optionally paste a job description. The platform:

1. Extracts skills using a spaCy EntityRuler pipeline with a custom ontology
2. Predicts the most likely job role using a TF-IDF + LR + RF ensemble
3. Matches the resume against the JD using semantic similarity and concept expansion
4. Identifies skill gaps ranked by role-specific criticality
5. Generates a downloadable PDF report with explanations for every decision

---

## Architecture

```
PDF resume
    │
    ▼
pdfplumber ── raw text
    │
    ▼
SkillExtractor (core/skill_extractor.py)
    ├── spaCy EntityRuler  — 80+ canonical skills, 200+ aliases
    ├── Regex fallback      — hyphenated / version-suffixed forms
    └── Context annotation  — section, frequency, semantic concepts
    │
    ├──────────────────────────────────────┐
    ▼                                      ▼
RolePredictor                        SemanticMatcher
(core/role_predictor.py)             (core/semantic_matcher.py)
    │                                      │
    ├── TF-IDF (1–3 grams)                 ├── Concept expansion
    ├── Logistic Regression (60%)          ├── TF-IDF cosine similarity
    ├── Random Forest (40%)                ├── Skill-level match (3 tiers)
    └── Explainability via LR coefs        └── Explainability per skill
    │                                      │
    └──────────────┬───────────────────────┘
                   ▼
            Analyzer orchestrator
            (core/analyzer.py)
                   │
                   ├── Quality score (4 dimensions)
                   ├── Section detection
                   ├── ATS recommendations
                   └── Gap analysis with learning path
                   │
                   ▼
            PDF Report  /  Streamlit UI
```

---

## NLP Pipeline

### Skill Extraction — `core/skill_extractor.py`

**Problem:** Static keyword lists break on aliases, abbreviations, and version-suffixed tokens.
`reactjs`, `react.js`, `react hooks`, and `React` all refer to the same skill.

**Solution:** A spaCy `EntityRuler` built on a hand-crafted ontology of 80+ canonical skill names
and 200+ surface aliases. The ruler tokenises normalised text and matches multi-word patterns
natively (`github actions`, `ci/cd`, `machine learning`).

A regex fallback runs after the ruler to catch forms that survive tokenisation differently:
hyphenated variants (`docker-compose`), version numbers (`java 17`), plus signs (`c++`).

Each detected skill is annotated with:
- **Section** — which resume section it first appears in (Experience, Skills, Projects, etc.)
- **Frequency** — mention count (capped at 10)
- **Semantic concepts** — the concept cluster the skill belongs to (used by the matcher)
- **Category** — Frontend / Backend / Database / DevOps & Cloud / Data & ML / Tools

### Semantic Concept Map

Maps each skill to broader concept labels:

```
React       → [frontend, ui-development, component-architecture, spa]
Docker      → [devops, containerization, deployment, infrastructure]
PostgreSQL  → [database, relational-database, sql-database]
```

These concepts are the bridge between different vocabulary choices in resume vs JD.

---

## Semantic Matching — `core/semantic_matcher.py`

**Problem:** "frontend development" in a JD scores zero against a resume listing
`React, TypeScript, Next.js` under exact keyword matching.

**Approach:**

**Step 1 — Concept expansion.** Before vectorisation, both texts are enriched
with synonym tokens from the ontology. A resume containing `React` has `frontend`,
`ui-development`, `spa` appended. A JD containing `frontend development` has
`react`, `angular`, `vue`, `html`, `css` appended. Both documents now share
vocabulary for the same domain.

**Step 2 — TF-IDF cosine similarity.** After expansion, both documents are
vectorised with TF-IDF (word 1–2 grams, sublinear TF scaling, 6k vocabulary).
Cosine similarity measures document-level alignment — a principled comparison
that is length-agnostic and doesn't inflate with shared stopwords.

**Step 3 — Skill-level matching (3 tiers).**
For each skill in the JD, three match types are tested in priority order:

| Tier | Condition | Example |
|------|-----------|---------|
| Exact | Skill name in resume skill list | JD: `Docker` · Resume: `Docker` |
| Semantic | Concept clusters overlap | JD: `Vue.js` · Resume: `React` (both → `frontend`) |
| Alias | Surface alias in raw resume text | JD: `Node.js` · Resume: `expressjs` |

**Step 4 — Weighted composite score.**

```
Overall = 0.45 × TF-IDF cosine + 0.55 × weighted skill coverage
```

Exact matches count as 1.0, semantic as 0.80, alias as 0.65.

Every matched and missing skill carries a plain-English explanation string
surfaced in the UI and PDF report.

---

## Role Prediction — `core/role_predictor.py`

**Training corpus:** 80+ labelled resume snippets across 12 role classes
(Full Stack Developer, Frontend Developer, Backend Developer, Software Engineer,
Data Scientist, Data Analyst, DevOps Engineer, Cloud Architect, Product Manager,
QA Engineer, Mobile Developer, Security Engineer).

**Feature extraction:** TF-IDF with 1–3 word n-grams, sublinear TF scaling,
8,000-feature vocabulary. Text is lowercased and stripped of punctuation before
vectorisation.

**Models:**

- **Logistic Regression** (C=1.0, L2, lbfgs, 600 iterations) — primary model.
  Chosen because its coefficient matrix is directly interpretable: the top positive
  coefficients for each class identify which terms most strongly signal that role.
  These are surfaced in the UI as "Key TF-IDF Features."

- **Random Forest** (120 trees, max depth 14) — captures non-linear interactions
  that LR misses. The combination `kubernetes + terraform` is stronger evidence for
  DevOps than either term alone; a decision tree can represent this.

**Ensemble:** `0.60 × LR probabilities + 0.40 × RF probabilities`. LR weighted
higher because it produces better-calibrated probabilities on small corpora.

**Explainability:** Each prediction returns:
- Full probability distribution over all 12 roles
- Whether LR and RF independently agree (calibration signal)
- Top TF-IDF feature terms from the resume driving the prediction
- Plain-English explanation string

---

## PDF Reporting — `core/report_generator.py`

Built with ReportLab Platypus (no coordinate math — reflows automatically).

Sections:
1. Header — overall scores, predicted role, word count
2. Role Prediction — probability table, model agreement, key features
3. Skill Inventory — categorised by domain with section provenance
4. JD Semantic Match — score breakdown, per-skill match detail table
5. Skill Gap & Learning Path — prioritised with concrete resources
6. Resume Quality — dimension breakdown + section checklist
7. Improvement Recommendations — priority-ordered with rationale
8. NLP & ML Pipeline — transparency table explaining each algorithm

---

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Requirements

```
streamlit>=1.28.0
pdfplumber>=0.10.0
spacy>=3.7.0
scikit-learn>=1.3.0
reportlab>=4.0.0
numpy>=1.24.0
```

---

## Project structure

```
resume_analyzer/
├── app.py                      Streamlit UI — clean, product-focused
├── requirements.txt
├── README.md
└── core/
    ├── __init__.py
    ├── skill_extractor.py      spaCy EntityRuler + ontology + regex fallback
    ├── semantic_matcher.py     TF-IDF cosine + concept expansion + explainability
    ├── role_predictor.py       LR + RF ensemble + feature importance
    ├── analyzer.py             Orchestration, quality scoring, recommendations
    └── report_generator.py    ReportLab PDF report
```

---

## Design

Interface closest reference: Notion, Linear, Cursor.
Flat, monochrome, typographically driven.
No gradients, no glassmorphism, no decorative AI imagery.
Every visual element encodes information or explains a decision.

---

## What this is not

- Not a ChatGPT wrapper or LLM-based tool
- Not a keyword counter
- Not a SaaS landing page
- Not claiming AGI or "advanced AI reasoning"

What recruiters should take away:
> This student built a resume analysis platform using NLP (spaCy EntityRuler),
> semantic similarity (TF-IDF cosine with concept expansion), and machine learning
> (Logistic Regression + Random Forest ensemble). Every algorithm is named,
> explained, and traceable in the codebase.
