# Resume Intelligence Platform

A resume analysis platform built using **Natural Language Processing (NLP)**, **semantic matching**, and **machine learning**.

Unlike traditional ATS keyword checkers, the platform analyzes resume content semantically, predicts likely job roles, identifies skill gaps, and generates explainable recommendations.

---

## Features

### Resume Parsing

* Extracts text from PDF resumes using `pdfplumber`
* Detects sections such as Skills, Experience, Projects, and Education
* Computes resume quality metrics and completeness checks

### NLP-Based Skill Extraction

* spaCy `EntityRuler` pipeline with a custom skill ontology
* 80+ canonical skills and 200+ aliases
* Handles abbreviations, alternate spellings, and versioned technologies
* Regex fallback for difficult patterns (`docker-compose`, `c++`, `java 17`)

### Semantic Job Matching

* Concept expansion using a handcrafted skill ontology
* TF-IDF cosine similarity for document-level matching
* Multi-tier skill matching:

  * Exact Match
  * Semantic Match
  * Alias Match
* Explainable match reasoning for every detected skill

### Machine Learning Role Prediction

* TF-IDF feature extraction (1–3 grams)
* Logistic Regression + Random Forest ensemble
* Predicts among 12 software and data-related roles
* Provides confidence scores and feature-based explanations

### Skill Gap Analysis

* Identifies missing skills from the target role or job description
* Prioritizes gaps by importance
* Generates actionable learning recommendations

### PDF Report Generation

* Downloadable professional report
* Detailed score breakdowns
* Role prediction explanations
* Skill inventory and gap analysis
* Resume improvement recommendations

---

## System Architecture

```text
PDF Resume
     │
     ▼
Text Extraction
(pdfplumber)
     │
     ▼
Skill Extraction
(spaCy EntityRuler + Regex)
     │
 ┌───┴─────────────┐
 ▼                 ▼

Role Prediction    Semantic Matching
(TF-IDF + ML)      (Concept Expansion +
                   TF-IDF Similarity)

 └───────┬─────────┘
         ▼

   Resume Analyzer
         │
         ▼

PDF Report + Streamlit UI
```

---

## NLP Pipeline

### Skill Extraction

A custom spaCy EntityRuler identifies technologies and tools using a curated ontology.

Examples:

| Detected Variants              | Canonical Skill |
| ------------------------------ | --------------- |
| ReactJS, React.js, React Hooks | React           |
| NodeJS, Node.js                | Node.js         |
| Postgre, PostgreSQL            | PostgreSQL      |

Each skill is enriched with:

* Resume section location
* Mention frequency
* Category classification
* Semantic concept mappings

---

### Semantic Matching

Traditional keyword matching fails when resumes and job descriptions use different terminology.

Example:

**Resume**

```text
React, TypeScript, Next.js
```

**Job Description**

```text
Frontend Development
```

The platform expands both documents using shared concept labels before comparison.

Example:

```text
React
→ frontend
→ ui-development
→ component-architecture

Frontend Development
→ react
→ angular
→ vue
→ html
→ css
```

This enables meaningful similarity scoring beyond exact keyword overlap.

---

## Machine Learning Pipeline

### Role Prediction Model

**Feature Extraction**

* TF-IDF Vectorization
* 1–3 gram vocabulary
* Sublinear term frequency scaling

**Models**

* Logistic Regression (60%)
* Random Forest (40%)

**Supported Roles**

* Full Stack Developer
* Frontend Developer
* Backend Developer
* Software Engineer
* Data Scientist
* Data Analyst
* DevOps Engineer
* Cloud Architect
* Product Manager
* QA Engineer
* Mobile Developer
* Security Engineer

The ensemble combines interpretability and non-linear pattern recognition while providing explainable predictions.

---

## Tech Stack

### Backend

* Python
* spaCy
* scikit-learn
* NumPy

### Resume Processing

* pdfplumber

### Reporting

* ReportLab

### Frontend

* Streamlit

---

## Project Structure

```text
resume-analyzer/
│
├── app.py
├── requirements.txt
├── README.md
│
└── core/
    ├── skill_extractor.py
    ├── semantic_matcher.py
    ├── role_predictor.py
    ├── analyzer.py
    └── report_generator.py
```

---

## Installation

```bash
git clone https://github.com/your-username/resume-analyzer.git

cd resume-analyzer

pip install -r requirements.txt

streamlit run app.py
```

---

## Why This Project?

Most resume analyzers rely on simple keyword counting.

This project focuses on applying real NLP and machine learning techniques:

* Custom spaCy EntityRuler pipeline
* Semantic skill understanding
* TF-IDF based document similarity
* Explainable machine learning predictions
* Automated PDF reporting

The goal is not to maximize buzzwords, but to build a transparent and technically grounded system that demonstrates practical NLP and ML engineering.

---

## Future Improvements

* Larger training dataset
* Transformer-based semantic embeddings
* Skill proficiency estimation
* Industry-specific role prediction
* Benchmarking against real ATS systems

---

## License

MIT License

