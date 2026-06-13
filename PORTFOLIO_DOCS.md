# Resume Intelligence Platform — Written Deliverables

---

## 1. Resume Bullet Points

Use these on your resume under a Projects section.
Pick 3–4 based on available space. Prioritise in order listed.

---

**Resume Intelligence Platform** · Python, spaCy, scikit-learn, Streamlit, ReportLab

- Built a custom spaCy EntityRuler pipeline with an ontology of 80+ canonical skills and 200+ surface aliases to extract skills from resumes via NLP pattern matching — replacing brittle static keyword lists with a linguistically-aware entity recogniser.

- Implemented semantic matching using TF-IDF vectorisation and cosine similarity with bidirectional concept expansion, enabling resume-to-JD alignment across vocabulary mismatches (e.g. "React" matching "frontend development" via shared concept cluster).

- Trained a Logistic Regression + Random Forest ensemble on 80+ labelled resume snippets across 12 role classes; surfaced explainability via LR coefficient inspection, returning the TF-IDF features that most strongly signal each predicted role.

- Generated structured PDF reports using ReportLab Platypus containing skill-gap analysis, role probability distributions, per-skill match annotations (exact / semantic / alias), and prioritised learning recommendations with concrete resources.

- Designed a clean Streamlit interface following Notion/Linear design principles — flat, typographically-driven, no decorative elements — with per-decision explanations surfaced throughout the UI.

---

### Condensed version (1–2 bullets, tight space)

- Built a resume analysis platform using spaCy NER for skill extraction, TF-IDF cosine similarity with concept expansion for semantic JD matching, and a Logistic Regression + Random Forest ensemble for role prediction across 12 classes; generates downloadable PDF reports with skill-gap analysis and learning recommendations.

- Replaced keyword-counting with a two-stage NLP pipeline (spaCy EntityRuler + regex fallback) and semantic matching that bridges vocabulary gaps via a hand-crafted concept ontology — enabling "React" on a resume to match "frontend development" in a JD without exact string overlap.

---

## 2. Portfolio Case Study

*Use this in a personal portfolio, GitHub README hero section, or LinkedIn featured project.*

---

### Resume Intelligence Platform

**A resume analysis platform built using NLP, semantic matching, and machine learning.**

---

#### The Problem

Most resume analysis tools are keyword counters. They check whether specific strings appear in a document and report a percentage. This breaks in two predictable ways:

1. A resume listing `React, TypeScript, Next.js` scores zero against a JD asking for "frontend development" — even though the candidate is clearly qualified.
2. A resume that keyword-stuffs the exact phrases from a JD scores perfectly — whether or not any real skill is present.

The goal was to build something more honest: a system that understands meaning, not just string overlap.

---

#### What I built

A resume analysis platform with four distinct technical components:

**1. NLP Skill Extraction (spaCy EntityRuler)**

The first problem to solve was skill identification. Static keyword lists break on aliases: `reactjs`, `react.js`, `react hooks`, `React Native`, and `React` all refer to the same technology. A list needs to enumerate every variation. An EntityRuler with a canonical ontology does not.

I built a custom spaCy pipeline on the blank English model — no external transformer download — with an ontology of 80+ canonical skills mapped to 200+ surface aliases. The EntityRuler handles multi-word patterns natively. A regex fallback catches hyphenated and version-suffixed forms the tokeniser might split differently.

Each detected skill is annotated with the resume section it appears in, its mention frequency, and the semantic concept cluster it belongs to (used in the next step).

**2. Semantic Matching (TF-IDF cosine + concept expansion)**

The core insight: before measuring similarity, expand both documents with shared vocabulary.

A hand-crafted ontology maps each skill to broader concept labels. `React` maps to `[frontend, ui-development, component-architecture, SPA]`. `Docker` maps to `[devops, containerization, deployment, infrastructure]`. Before vectorisation, the resume and JD are each enriched with these tokens. A JD that says "frontend development" gains `react, angular, vue, html, css`. A resume listing `React` gains `frontend, SPA, ui-development`. Now both documents share vocabulary that TF-IDF can compare.

TF-IDF with 1–2 word n-grams and sublinear TF scaling then computes cosine similarity between the two expanded documents. This is a principled document comparison that is length-agnostic and doesn't inflate with shared stopwords.

Skill-level matching runs separately with three tiers: exact name match, semantic match via concept cluster overlap, and alias match via surface form in raw text. Every skill result carries a plain-English explanation: *"Matched via shared concept 'frontend'. Your 'React' covers this domain."*

**3. Role Prediction (Logistic Regression + Random Forest ensemble)**

I trained two classifiers on a corpus of 80+ labelled resume snippets across 12 role classes. Features are TF-IDF vectors with 1–3 word n-grams (8,000-feature vocabulary).

Logistic Regression is the primary model — not because it's more accurate, but because it's interpretable. Its coefficient matrix identifies which TF-IDF terms most strongly signal each role. These feature weights are extracted and shown to the user: *"Key features for Full Stack Developer: react, nodejs, postgresql, docker."*

Random Forest captures non-linear interactions LR misses. The co-occurrence of `kubernetes + terraform` is stronger evidence for DevOps than either alone; a decision tree represents this naturally.

The ensemble is 60% LR + 40% RF. Both models run independently and their agreement is reported as a calibration signal.

**4. PDF Reporting (ReportLab Platypus)**

Every result that appears in the UI also appears in a downloadable PDF report. Built with ReportLab's Platypus layout engine (no manual coordinate math). The report contains: role probability distribution with model agreement indicator, skill inventory by domain category, per-skill match detail table with match-type annotations, skill gap ranked by role-specific criticality, quality dimension breakdown, and a pipeline transparency section explaining each algorithm.

---

#### Engineering decisions worth explaining

**Why spaCy blank model, not a pre-trained one?**
The blank model with a custom EntityRuler is deterministic, fast, and requires no download. Pre-trained models would add 40–300 MB of dependencies and latency for a task that is fundamentally a structured pattern-matching problem, not free-form NER.

**Why TF-IDF, not a sentence transformer?**
Sentence transformers require downloading 80+ MB models. TF-IDF with concept expansion achieves the vocabulary bridging goal at a fraction of the complexity. The semantic understanding here is domain-specific and structured — it's better served by an explicit ontology than by a black-box embedding model.

**Why Logistic Regression over Random Forest as primary?**
Interpretability. When the system tells a user "you were predicted as a Full Stack Developer," it should be able to say *why*. LR's coefficient matrix makes this trivial. RF does not provide per-prediction feature attributions without additional overhead.

**Why synthetic training data?**
Real resume data is difficult to label at scale and raises privacy concerns. Synthetic snippets written to mirror realistic resume language (varied density, mixed terminology, realistic abbreviations) give the model enough signal for a 12-class classification problem at this scope.

---

#### Results

- 23 skills extracted from Saanvi Gupta's resume (a real B.Tech CS undergraduate resume), including `Supabase`, `Vite`, `Tailwind CSS`, `Vercel` — technologies absent from most static skill lists.
- Role prediction: Full Stack Developer at 40% ensemble confidence, with LR and RF in agreement.
- Against a representative Full Stack JD: 7 exact matches, 6 semantic matches, 4 missing skills (Docker, Kubernetes, GitHub Actions, Terraform) — with a concrete learning resource for each.

---

#### Tech stack

Python · spaCy · scikit-learn (TF-IDF, Logistic Regression, Random Forest) · ReportLab · pdfplumber · Streamlit · NumPy

---

## 3. Architecture Explanation

*Use this in a technical interview, README deep-dive, or engineering blog post.*

---

### System overview

The platform is a five-module Python application. Each module has a single responsibility and a clean interface. The Streamlit app is a thin shell that calls the core modules; the core modules have no Streamlit dependency and are independently testable.

```
core/skill_extractor.py     Ingests raw text → returns skill list + metadata
core/semantic_matcher.py    Ingests resume text + JD text → returns match result
core/role_predictor.py      Ingests resume text → returns role probability distribution
core/analyzer.py            Orchestrates all three, computes quality score + recommendations
core/report_generator.py    Ingests analysis result → returns PDF bytes
app.py                      Streamlit shell — file upload, UI, download
```

---

### Data flow

```
1.  User uploads PDF
2.  pdfplumber extracts raw text (page-by-page, joined with newlines)
3.  SkillExtractor.extract_with_context(text)
      → spaCy EntityRuler pass (multi-word pattern matching)
      → regex fallback pass (word-boundary anchored)
      → section detection (regex-based header identification)
      → per-skill metadata: {section, frequency, semantic_concepts, category}
4.  RolePredictor.predict(text)
      → _preprocess: lowercase, strip punctuation
      → TF-IDF.transform (fitted at init time on training corpus)
      → lr.predict_proba + rf.predict_proba
      → 0.60 * lr_probs + 0.40 * rf_probs
      → top_role, confidence, predictions[:5], top_features, explanation
5.  SemanticMatcher.compute_match(resume_text, jd_text, resume_skills, jd_skills)
      → _expand_text(resume), _expand_text(jd)
      → TF-IDF.fit_transform([expanded_resume, expanded_jd])
      → cosine_similarity
      → per-JD-skill tier matching (exact → semantic → alias)
      → weighted composite score
      → explanation string
6.  SemanticMatcher.skill_gap_analysis(missing_skills, target_role)
      → priority lookup from ROLE_SKILL_PRIORITY
      → learning resource lookup from _LEARNING_RESOURCES
7.  Analyzer quality scoring
      → section_score (section presence / max)
      → skill_score (skill count normalised at 20)
      → length_score (word count bands)
      → diversity_score (number of distinct categories)
8.  Analyzer ATS recommendations
      → structural gap checks (missing sections)
      → content checks (no numbers, no GitHub URL, weak verbs)
      → length checks (too short / too long)
9.  generate_pdf_report(analysis_dict)
      → ReportLab Platypus document build
      → returns bytes
10. Streamlit renders results, provides download button
```

---

### Key design choices

**Singletons for NLP components.** `SkillExtractor`, `SemanticMatcher`, and `RolePredictor` are expensive to initialise (building the EntityRuler pattern graph, fitting the TF-IDF vectoriser, training both classifiers). Module-level singletons ensure they are constructed once per process, not per request.

**Training at init time.** The ML models train on the synthetic corpus when `RolePredictor()` is first instantiated (~50 ms). There is no serialisation / deserialisation cycle. This keeps the codebase dependency-free (no `joblib`, no model files) and ensures the training data and models are always in sync.

**Immutable analysis results.** The `analyze_with_jd` and `analyze_resume_only` functions return plain Python dicts. No state mutation, no class with mutable fields. The Streamlit app stores this dict in `st.session_state` and reads from it across rerenders.

**Separate TF-IDF instances.** The role predictor and semantic matcher each own their own `TfidfVectorizer` instance. The predictor's vectoriser is fitted on the training corpus (fixed vocabulary). The matcher's vectoriser is fitted fresh on each resume+JD pair (dynamic vocabulary). Sharing a vectoriser would require careful sequencing; keeping them separate eliminates the coupling.

---

## 4. Recruiter-Focused Project Summary

*Use this in a cover letter, LinkedIn summary, or when explaining the project verbally.*

---

### What the project is

A resume analysis platform I built from scratch using Python. It ingests a PDF resume, extracts skills using natural language processing, predicts the most likely job role using machine learning, and — when given a job description — identifies which skills are missing and how to acquire them. Everything is delivered in the UI and as a downloadable PDF report.

### The engineering depth

**NLP:** I built a skill extraction pipeline using spaCy's EntityRuler. Rather than checking whether specific strings appear in a document, the pipeline uses a custom ontology of 80+ technologies and 200+ aliases that maps surface forms to canonical names. This means `reactjs`, `react.js`, and `react hooks` all correctly identify the same skill. The pipeline also detects which resume section each skill appears in.

**Semantic matching:** The core technical challenge. A JD that asks for "frontend development" has zero keyword overlap with a resume listing `React, TypeScript, Next.js` — even though the candidate is qualified. I solved this by building a concept ontology that maps each technology to broader domain labels, then enriching both the resume and JD with those labels before computing TF-IDF cosine similarity. The system can now match "React experience" against "frontend engineer role" without exact string overlap.

**Machine learning:** Role prediction uses a Logistic Regression and Random Forest ensemble trained on a labelled corpus of resume snippets across 12 role classes. I chose Logistic Regression as the primary model specifically because its coefficients are interpretable — the system can explain *why* it predicted a given role by showing which resume terms have the highest weight for that class. The Random Forest captures non-linear feature interactions that LR cannot represent.

**Reporting:** Results are delivered both in the Streamlit UI and as a downloadable PDF report (ReportLab). Every match and prediction includes a plain-English explanation. The goal was a tool that a candidate can act on, not just read.

### What this demonstrates

- Ability to translate a vague problem ("better than keyword matching") into a concrete technical architecture
- Knowledge of NLP fundamentals (entity recognition, tokenisation, pattern matching)
- Working knowledge of ML classification (TF-IDF features, Logistic Regression, Random Forest, ensemble weighting)
- Understanding of when to use a simple model (TF-IDF + LR) vs. a complex one (transformer embeddings), and why
- End-to-end product thinking: the technical work feeds a practical output (PDF report, actionable recommendations) rather than stopping at model accuracy

### What it is not

Not a wrapper around an LLM API. Not a keyword frequency counter. Not a proof-of-concept with placeholder logic. Every component — extraction, matching, prediction, reporting — is implemented and works on real resumes.
