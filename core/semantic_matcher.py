"""
Semantic matching engine.

Problem being solved:
    Exact keyword matching fails silently. A JD that says "frontend development"
    will score a resume listing "React, TypeScript, Next.js" as a zero match
    even though the candidate is clearly qualified.

Approach:
    1. Concept expansion — before vectorisation, both texts are enriched with
       synonym clusters and skill→concept mappings from the ontology.
       "React" on a resume adds tokens: "frontend ui-development spa component".
       "frontend development" in a JD adds: "react angular vue html css".

    2. TF-IDF cosine similarity — after expansion, both documents are
       vectorised with TF-IDF (word 1-2 grams, sublinear TF) and their
       cosine similarity is computed. This captures document-level alignment
       that a skill checklist cannot.

    3. Skill-level matching with semantic bridging — for each skill in the JD,
       we test three match tiers:
         a. Exact   — the skill appears directly in the resume skill list
         b. Semantic — the skill's concept cluster intersects the resume's
                       concept cloud (React on resume → "frontend" concept →
                       matches JD skill "Vue.js" which also maps to "frontend")
         c. Alias   — a surface alias of the JD skill appears in the raw
                       resume text (e.g. "expressjs" matching "Node.js")

    4. Weighted composite score — overall match = 45% semantic text similarity
       + 55% skill match (with exact > semantic > alias weighting).

Explainability:
    Every matched and missing skill carries a match_type and an explanation
    string. The UI and PDF report surface these so the candidate understands
    *why* a skill matched or didn't.
"""

import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .skill_extractor import SKILL_ONTOLOGY, SEMANTIC_CONCEPTS


# ── Semantic Synonym Map ───────────────────────────────────────────────────────
# Bidirectional: a JD concept → the skills that cover it, and vice versa.
# Applied during text expansion so TF-IDF sees shared vocabulary even when
# the original texts use different terminology.
SEMANTIC_SYNONYMS: Dict[str, List[str]] = {
    # Frontend concepts
    "frontend":                  ["react", "angular", "vue", "nextjs", "html",
                                   "css", "typescript", "javascript", "ui development"],
    "frontend development":      ["react", "vue", "angular", "html", "css",
                                   "typescript"],
    "ui development":            ["react", "vue", "angular", "html", "css"],
    "client side":               ["react", "javascript", "typescript", "html", "css"],
    "single page application":   ["react", "vue", "angular", "nextjs"],
    "spa":                       ["react", "vue", "angular"],
    "component architecture":    ["react", "vue", "angular", "svelte"],
    "responsive design":         ["css", "html", "tailwind", "bootstrap"],
    "ssr":                       ["nextjs", "nuxt", "sveltekit"],

    # Backend concepts
    "backend":                   ["nodejs", "python", "java", "django", "fastapi",
                                   "flask", "spring", "go", "rust"],
    "backend development":       ["nodejs", "python", "java", "express", "django"],
    "server side":               ["nodejs", "python", "java", "php", "ruby"],
    "api development":           ["rest api", "graphql", "nodejs", "python",
                                   "fastapi"],
    "rest api":                  ["nodejs", "python", "fastapi", "flask", "django",
                                   "express"],
    "microservices architecture":["docker", "kubernetes", "microservices", "api",
                                   "spring boot"],

    # Full-stack concepts
    "full stack":                ["react", "nodejs", "javascript", "typescript",
                                   "database", "docker"],
    "fullstack":                 ["react", "nodejs", "javascript"],
    "end to end":                ["react", "nodejs", "database", "docker"],

    # Cloud / infra
    "cloud":                     ["aws", "azure", "gcp", "cloud infrastructure"],
    "infrastructure":            ["aws", "docker", "kubernetes", "terraform",
                                   "linux"],
    "devops":                    ["docker", "kubernetes", "ci/cd", "aws",
                                   "jenkins", "terraform"],
    "deployment":                ["docker", "kubernetes", "ci/cd", "aws", "vercel"],
    "containerization":          ["docker", "kubernetes"],
    "continuous integration":    ["ci/cd", "jenkins", "github actions", "gitlab ci"],
    "infrastructure as code":    ["terraform", "ansible", "pulumi"],
    "cloud native":              ["kubernetes", "docker", "aws", "microservices"],

    # Data / ML
    "data engineering":          ["python", "spark", "sql", "pandas"],
    "machine learning":          ["python", "tensorflow", "pytorch",
                                   "scikit-learn", "ml"],
    "data science":              ["python", "pandas", "numpy", "sql",
                                   "machine learning", "jupyter"],
    "artificial intelligence":   ["machine learning", "deep learning",
                                   "neural networks", "python"],
    "nlp":                       ["natural language processing", "spacy",
                                   "transformers", "python"],
    "deep learning":             ["tensorflow", "pytorch", "neural networks",
                                   "keras"],
    "statistical analysis":      ["python", "r", "pandas", "numpy",
                                   "data analysis"],
    "data visualization":        ["tableau", "power bi", "matplotlib", "plotly",
                                   "seaborn"],

    # Databases
    "database":                  ["sql", "postgresql", "mysql", "mongodb", "redis"],
    "relational database":       ["sql", "postgresql", "mysql", "sqlite"],
    "nosql":                     ["mongodb", "redis", "dynamodb", "elasticsearch",
                                   "firebase"],
    "caching":                   ["redis", "memcached"],

    # Testing / quality
    "testing":                   ["jest", "pytest", "selenium", "cypress",
                                   "unit testing", "integration testing"],
    "quality assurance":         ["testing", "selenium", "cypress",
                                   "test automation"],
    "tdd":                       ["jest", "pytest", "unit testing", "testing"],

    # Practices
    "version control":           ["git", "github", "gitlab"],
    "agile development":         ["agile", "scrum", "sprint", "kanban"],
    "object oriented programming": ["java", "python", "c#", "oop"],
    "functional programming":    ["javascript", "python", "scala"],
    "system design":             ["distributed systems", "scalability",
                                   "high availability", "architecture"],
    "security":                  ["oauth", "jwt", "owasp", "authentication",
                                   "encryption"],
}


def _expand_text(text: str) -> str:
    """
    Enrich a text document with synonym and concept tokens.

    Why:
        TF-IDF is a bag-of-words model — it cannot infer that "React developer"
        and "frontend engineer" describe the same capability. Expansion
        bridges this by injecting shared vocabulary before vectorisation.

    What it adds:
        - For each detected skill: its concept cluster tokens
          ("React" → "frontend ui-development spa")
        - For each concept phrase found: its canonical synonyms
          ("frontend" → "react angular vue html css")
        - Bidirectional: runs both directions so resume and JD meet in the
          middle of the vocabulary space.
    """
    text_lower = text.lower()
    extra: List[str] = []

    for skill, concepts in SEMANTIC_CONCEPTS.items():
        if skill.lower() in text_lower:
            extra.extend(concepts)

    for concept, synonyms in SEMANTIC_SYNONYMS.items():
        if concept in text_lower:
            extra.extend(synonyms)
        else:
            for syn in synonyms:
                if syn in text_lower:
                    extra.append(concept)
                    break

    return (text + " " + " ".join(extra)) if extra else text


# ── Learning resources ─────────────────────────────────────────────────────────
_LEARNING_RESOURCES: Dict[str, str] = {
    "React":           "react.dev — official docs with interactive tutorial",
    "Node.js":         "nodejs.org docs + Fireship Node.js crash course",
    "TypeScript":      "typescriptlang.org handbook",
    "Docker":          "docs.docker.com — Get Started tutorial",
    "Kubernetes":      "kubernetes.io — interactive tutorials",
    "AWS":             "AWS Skill Builder — free Solutions Architect learning path",
    "Python":          "python.org tutorial or Harvard's CS50P (free)",
    "Machine Learning":"Andrew Ng's ML Specialization on Coursera",
    "PostgreSQL":      "postgresql.org tutorial",
    "CI/CD":           "GitHub Actions docs + GitHub Learning Lab",
    "GraphQL":         "howtographql.com",
    "Terraform":       "developer.hashicorp.com/terraform/tutorials",
    "Testing":         "Jest docs + Kent C. Dodds testing series",
    "Git":             "Pro Git book — free at git-scm.com",
    "Agile":           "Scrum Guide — scrumguides.org",
    "Redis":           "redis.io — interactive tutorial",
    "MongoDB":         "mongodb.com/docs — free MongoDB University",
    "Django":          "djangoproject.com official tutorial",
    "FastAPI":         "fastapi.tiangolo.com — interactive docs",
    "Vue.js":          "vuejs.org — official guide",
    "Angular":         "angular.io — Tour of Heroes tutorial",
    "Next.js":         "nextjs.org/learn — official course",
    "scikit-learn":    "scikit-learn.org/stable/tutorial",
    "Pandas":          "pandas.pydata.org getting started tutorials",
    "Linux":           "linuxcommand.org + OverTheWire Bandit wargame",
    "Security":        "OWASP Top 10 guide — owasp.org",
    "System Design":   "Designing Data-Intensive Applications (Kleppmann)",
    "Microservices":   "microservices.io — patterns by Chris Richardson",
    "GCP":             "Google Cloud Skills Boost — free learning paths",
    "Azure":           "Microsoft Learn — free Azure learning paths",
    "Elasticsearch":   "elastic.co/guide — getting started",
    "Spark":           "spark.apache.org — quick start + Databricks academy",
    "Tableau":         "tableau.com/learn — free training videos",
    "NLP":             "Hugging Face NLP course — huggingface.co/learn",
    "Deep Learning":   "fast.ai — Practical Deep Learning (free)",
}

# Role-specific skill priority weights (higher = more critical for the role)
_ROLE_SKILL_PRIORITY: Dict[str, Dict[str, int]] = {
    "Full Stack Developer": {
        "React": 10, "Node.js": 10, "PostgreSQL": 8, "REST API": 9,
        "Git": 9, "Docker": 7, "TypeScript": 8, "CI/CD": 6,
        "MongoDB": 6, "AWS": 6,
    },
    "Frontend Developer": {
        "React": 10, "TypeScript": 9, "CSS": 8, "JavaScript": 9,
        "Next.js": 7, "Testing": 6, "Git": 9, "GraphQL": 5,
        "Webpack": 4, "Vite": 5,
    },
    "Backend Developer": {
        "Node.js": 10, "Python": 9, "PostgreSQL": 8, "Docker": 8,
        "REST API": 9, "Redis": 6, "CI/CD": 7, "AWS": 6, "GitHub Actions": 8,
        "SQL": 7, "Testing": 6,
    },
    "Software Engineer": {
        "Python": 9, "Git": 10, "SQL": 7, "Testing": 8,
        "System Design": 7, "Docker": 6, "CI/CD": 5, "Agile": 6,
    },
    "Data Scientist": {
        "Python": 10, "Machine Learning": 10, "Pandas": 9, "NumPy": 8,
        "scikit-learn": 9, "SQL": 7, "TensorFlow": 6, "PyTorch": 6,
        "Jupyter": 7, "Data Analysis": 9,
    },
    "Data Analyst": {
        "SQL": 10, "Python": 8, "Tableau": 7, "Power BI": 7,
        "Data Analysis": 10, "Pandas": 7, "Excel": 6,
    },
    "DevOps Engineer": {
        "Docker": 10, "Kubernetes": 10, "AWS": 9, "Terraform": 8,
        "CI/CD": 9, "Linux": 8, "Ansible": 6, "Python": 5,
        "GitHub Actions": 7,
    },
    "Cloud Architect": {
        "AWS": 10, "Terraform": 9, "Kubernetes": 9, "Azure": 7,
        "GCP": 7, "Security": 8, "Docker": 7, "Microservices": 8,
    },
    "Product Manager": {
        "Agile": 10, "Jira": 8, "SQL": 6, "Figma": 7,
        "Data Analysis": 7,
    },
    "QA Engineer": {
        "Testing": 10, "Python": 8, "CI/CD": 7, "Git": 8,
        "Selenium": 7, "Docker": 5,
    },
    "Mobile Developer": {
        "JavaScript": 8, "TypeScript": 8, "React": 7, "Git": 9,
        "REST API": 8, "Testing": 6, "Firebase": 7,
    },
    "Security Engineer": {
        "Security": 10, "Linux": 9, "Python": 8, "Git": 7,
        "AWS": 7, "Docker": 6, "CI/CD": 6,
    },
}


class SemanticMatcher:
    """
    Resume ↔ Job Description semantic matching.

    Produces an overall match score, per-skill match annotations,
    missing skill gap analysis, and learning recommendations — all
    with human-readable explanations for each decision.
    """

    def __init__(self):
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            analyzer="word",
            min_df=1,
            max_features=6000,
            sublinear_tf=True,
        )

    def compute_match(
        self,
        resume_text: str,
        jd_text: str,
        resume_skills: List[str],
        jd_skills: List[str],
    ) -> Dict:
        """
        Compute full semantic match between resume and JD.

        Returns a dict with:
            overall_score         : 0–100 composite integer
            semantic_similarity   : TF-IDF cosine similarity ×100
            skill_match_score     : weighted skill coverage ×100
            matched_skills        : list of JD skills found (any tier)
            missing_skills        : list of JD skills not found
            skill_details         : per-skill dict with match_type + explanation
            exact_matches         : count
            semantic_matches      : count
            total_jd_skills       : count
            explanation           : plain-English summary of the match
        """
        # ── 1. TF-IDF semantic similarity ──────────────────────────────────────
        r_exp = _expand_text(resume_text)
        j_exp = _expand_text(jd_text)
        try:
            mat = self._vectorizer.fit_transform([r_exp, j_exp])
            sim = float(np.clip(
                cosine_similarity(mat[0:1], mat[1:2])[0][0], 0, 1
            ))
        except Exception:
            sim = 0.0

        # ── 2. Skill-level matching ────────────────────────────────────────────
        resume_lower = {s.lower(): s for s in resume_skills}
        resume_text_lower = resume_text.lower()

        # Collect all concept tokens the resume carries
        resume_concepts: Set[str] = set()
        from .skill_extractor import get_skill_category
        for skill in resume_skills:
            for c in SEMANTIC_CONCEPTS.get(skill, []):
                resume_concepts.add(c.lower())
            for alias in SKILL_ONTOLOGY.get(skill, []):
                resume_concepts.add(alias.lower())

        skill_details: Dict[str, Dict] = {}
        matched: List[str] = []
        missing: List[str] = []

        for jd_skill in jd_skills:
            jd_lower = jd_skill.lower()

            # Tier 1: exact skill name match
            if jd_lower in resume_lower:
                skill_details[jd_skill] = {
                    "match_type": "exact",
                    "explanation": f"'{jd_skill}' appears directly in your skill list.",
                }
                matched.append(jd_skill)
                continue

            # Tier 2: semantic concept overlap
            jd_concepts = {c.lower() for c in SEMANTIC_CONCEPTS.get(jd_skill, [])}
            if jd_concepts & resume_concepts:
                shared = jd_concepts & resume_concepts
                # Find which resume skill provided the bridge
                bridge_skill = next(
                    (s for s in resume_skills
                     if any(c.lower() in shared
                            for c in SEMANTIC_CONCEPTS.get(s, []))),
                    None,
                )
                expl = (
                    f"Matched via shared concept '{next(iter(shared))}'."
                    + (f" Your '{bridge_skill}' covers this domain." if bridge_skill else "")
                )
                skill_details[jd_skill] = {
                    "match_type": "semantic",
                    "explanation": expl,
                }
                matched.append(jd_skill)
                continue

            # Tier 3: alias present in raw resume text
            jd_aliases = {a.lower() for a in SKILL_ONTOLOGY.get(jd_skill, [])}
            alias_found = next(
                (a for a in jd_aliases if a in resume_text_lower), None
            )
            if alias_found:
                skill_details[jd_skill] = {
                    "match_type": "alias",
                    "explanation": (
                        f"Matched alias '{alias_found}' found in your resume text."
                    ),
                }
                matched.append(jd_skill)
                continue

            # No match
            skill_details[jd_skill] = {
                "match_type": "missing",
                "explanation": (
                    f"'{jd_skill}' not found in your resume or its semantic cluster."
                ),
            }
            missing.append(jd_skill)

        # ── 3. Composite score ─────────────────────────────────────────────────
        if jd_skills:
            weighted = sum(
                1.0 if skill_details[s]["match_type"] == "exact"
                else 0.80 if skill_details[s]["match_type"] == "semantic"
                else 0.65          # alias
                for s in matched
            )
            skill_score = weighted / len(jd_skills)
        else:
            skill_score = 0.0

        overall = int(np.clip(sim * 0.45 + skill_score * 0.55, 0, 1) * 100)

        # ── 4. Plain-English match explanation ────────────────────────────────
        exact_n = sum(1 for v in skill_details.values()
                      if v["match_type"] == "exact")
        sem_n   = sum(1 for v in skill_details.values()
                      if v["match_type"] in ("semantic", "alias"))
        miss_n  = len(missing)

        if overall >= 75:
            verdict = "Strong match."
        elif overall >= 50:
            verdict = "Moderate match — targeted improvements will help."
        else:
            verdict = "Partial match — significant skill gaps exist."

        explanation = (
            f"{verdict} {exact_n} skills matched exactly, {sem_n} matched "
            f"semantically, and {miss_n} skills from the JD are missing."
        )

        return {
            "overall_score":       overall,
            "semantic_similarity": round(sim * 100, 1),
            "skill_match_score":   round(skill_score * 100, 1),
            "matched_skills":      matched,
            "missing_skills":      missing,
            "skill_details":       skill_details,
            "total_jd_skills":     len(jd_skills),
            "exact_matches":       exact_n,
            "semantic_matches":    sem_n,
            "explanation":         explanation,
        }

    def skill_gap_analysis(
        self,
        missing_skills: List[str],
        target_role: str,
    ) -> List[Dict]:
        """
        Rank missing skills by role-specific criticality and attach a
        concrete learning resource for each.
        """
        priorities = _ROLE_SKILL_PRIORITY.get(target_role, {})
        result = []
        for skill in missing_skills:
            p = priorities.get(skill, 3)
            result.append({
                "skill":          skill,
                "priority":       p,
                "priority_label": "High" if p >= 8 else "Medium" if p >= 5 else "Low",
                "resource":       _LEARNING_RESOURCES.get(
                    skill,
                    f"Search the official docs for '{skill}'"
                ),
            })
        result.sort(key=lambda x: x["priority"], reverse=True)
        return result


# ── Module-level singleton ─────────────────────────────────────────────────────
_matcher: SemanticMatcher | None = None


def get_matcher() -> SemanticMatcher:
    global _matcher
    if _matcher is None:
        _matcher = SemanticMatcher()
    return _matcher


# type hint fix for Set used in method
from typing import Set
