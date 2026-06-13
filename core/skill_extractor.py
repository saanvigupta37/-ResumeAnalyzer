"""
Skill extraction using spaCy EntityRuler + NLP patterns.

Pipeline:
  1. Normalize text (strip bullets, pipes, collapse whitespace)
  2. Run spaCy EntityRuler — matches canonical skills and all ontology aliases
  3. Fallback regex scan — catches hyphenated variants and version suffixes
  4. Context annotation — for each skill: which resume section, mention
     frequency, semantic concept cluster, and category label

No external model download required. Uses spaCy blank "en" model with a
hand-crafted ontology as the sole knowledge source.
"""

import re
import spacy
from typing import List, Dict, Set, Tuple


# ── Skill Ontology ─────────────────────────────────────────────────────────────
# canonical_name → [aliases/surface forms]
SKILL_ONTOLOGY: Dict[str, List[str]] = {
    # ── Frontend ──────────────────────────────────────────────────────────────
    "React":        ["reactjs", "react.js", "react js", "react hooks", "react native"],
    "Vue.js":       ["vue", "vuejs", "vue.js", "nuxt", "nuxtjs", "nuxt.js"],
    "Angular":      ["angular", "angularjs", "angular.js", "angular 2+"],
    "Next.js":      ["nextjs", "next.js", "next js"],
    "TypeScript":   ["typescript", "ts"],
    "JavaScript":   ["javascript", "js", "es6", "es2015", "ecmascript", "es6+"],
    "HTML":         ["html", "html5"],
    "CSS":          ["css", "css3", "scss", "sass", "less", "stylesheets"],
    "Tailwind CSS": ["tailwind", "tailwindcss", "tailwind css"],
    "Redux":        ["redux", "react-redux", "zustand", "mobx", "state management"],
    "GraphQL":      ["graphql", "graph ql", "apollo", "apollo client"],
    "Webpack":      ["webpack", "rollup", "parcel", "bundler"],
    "Vite":         ["vite", "vitejs", "vite.js"],
    "Svelte":       ["svelte", "sveltekit"],

    # ── Backend ───────────────────────────────────────────────────────────────
    "Node.js":      ["nodejs", "node.js", "node js", "express", "expressjs",
                     "express.js", "fastify", "hapi"],
    "Python":       ["python", "python3", "py"],
    "Django":       ["django", "django rest framework", "drf"],
    "FastAPI":      ["fastapi", "fast api"],
    "Flask":        ["flask", "flask api"],
    "Java":         ["java", "java 11", "java 17", "java 21"],
    "Spring Boot":  ["spring", "spring boot", "springboot", "spring mvc",
                     "spring framework"],
    "Go":           ["golang", "go lang", "go programming"],
    "Rust":         ["rust", "rust lang"],
    "Ruby":         ["ruby", "rails", "ruby on rails", "ror"],
    "PHP":          ["php", "laravel", "symfony"],
    "C#":           ["c#", "csharp", ".net", "dotnet", "asp.net"],
    "REST API":     ["rest", "rest api", "restful", "restful api",
                     "api development", "restful services"],
    "Microservices":["microservices", "micro services", "service mesh",
                     "event driven", "event-driven"],
    "C++":          ["c++", "cpp", "c plus plus"],

    # ── Databases ─────────────────────────────────────────────────────────────
    "PostgreSQL":   ["postgresql", "postgres", "psql"],
    "MySQL":        ["mysql", "mariadb"],
    "MongoDB":      ["mongodb", "mongo", "mongoose"],
    "Redis":        ["redis", "redis cache"],
    "Elasticsearch":["elasticsearch", "elastic", "opensearch"],
    "SQLite":       ["sqlite", "sqlite3"],
    "DynamoDB":     ["dynamodb", "dynamo"],
    "SQL":          ["sql", "t-sql", "pl/sql", "plsql"],
    "Supabase":     ["supabase"],
    "Firebase":     ["firebase", "firestore", "firebase auth", "firebase realtime"],

    # ── Cloud & DevOps ────────────────────────────────────────────────────────
    "AWS":           ["aws", "amazon web services", "ec2", "s3", "lambda",
                      "rds", "ecs", "eks", "cloudfront", "sqs", "sns"],
    "Azure":         ["azure", "microsoft azure", "azure devops"],
    "GCP":           ["gcp", "google cloud", "google cloud platform",
                      "bigquery", "gke", "cloud run"],
    "Docker":        ["docker", "containerization", "dockerfile", "docker compose",
                      "docker-compose"],
    "Kubernetes":    ["kubernetes", "k8s", "kubectl", "helm"],
    "Terraform":     ["terraform", "infrastructure as code", "iac"],
    "CI/CD":         ["ci/cd", "cicd", "continuous integration",
                      "continuous deployment", "continuous delivery", "pipeline",
                      "build pipeline"],
    "GitHub Actions":["github actions", "github workflows", "gh actions"],
    "Jenkins":       ["jenkins", "jenkins pipeline"],
    "Ansible":       ["ansible", "configuration management"],
    "Linux":         ["linux", "ubuntu", "centos", "debian", "bash",
                      "shell scripting", "shell script"],
    "Vercel":        ["vercel", "netlify"],
    "Nginx":         ["nginx", "apache", "web server"],

    # ── Data & ML ─────────────────────────────────────────────────────────────
    "Machine Learning": ["machine learning", "ml", "supervised learning",
                          "classification", "regression", "predictive modeling"],
    "Deep Learning":    ["deep learning", "neural network", "neural networks",
                          "dl", "ann"],
    "TensorFlow":       ["tensorflow", "tf", "keras"],
    "PyTorch":          ["pytorch", "torch"],
    "scikit-learn":     ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas":           ["pandas", "dataframes", "data frames"],
    "NumPy":            ["numpy", "np"],
    "Data Analysis":    ["data analysis", "data analytics",
                          "exploratory data analysis", "eda", "statistical analysis"],
    "NLP":              ["nlp", "natural language processing", "spacy", "nltk",
                          "text mining", "text classification", "named entity"],
    "Computer Vision":  ["computer vision", "opencv", "image processing", "cv2"],
    "Spark":            ["apache spark", "spark", "pyspark"],
    "Tableau":          ["tableau", "data visualization", "dataviz"],
    "Power BI":         ["power bi", "powerbi"],
    "Jupyter":          ["jupyter", "jupyter notebook", "ipynb", "colab"],
    "Matplotlib":       ["matplotlib", "seaborn", "plotly", "visualization"],

    # ── Tools & Practices ─────────────────────────────────────────────────────
    "Git":           ["git", "github", "gitlab", "version control",
                      "source control"],
    "Jira":          ["jira", "confluence", "atlassian"],
    "Figma":         ["figma", "design tools", "ui/ux", "prototyping",
                      "wireframing"],
    "Agile":         ["agile", "scrum", "kanban", "sprint", "agile methodology"],
    "System Design": ["system design", "distributed systems", "scalability",
                      "high availability", "load balancing"],
    "Testing":       ["unit testing", "integration testing", "tdd", "bdd",
                      "jest", "pytest", "selenium", "cypress", "test automation"],
    "Security":      ["cybersecurity", "owasp", "penetration testing", "security",
                      "sso", "oauth", "jwt", "authentication"],
    "Postman":       ["postman", "api testing", "insomnia"],
}

# ── Semantic Concept Map ───────────────────────────────────────────────────────
# Maps a canonical skill → broader concept clusters.
# Used by the semantic matcher to bridge vocabulary gaps:
#   JD says "frontend development" → resume has "React" → match via concept "frontend"
SEMANTIC_CONCEPTS: Dict[str, List[str]] = {
    "React":            ["frontend", "ui development", "component architecture", "spa"],
    "Vue.js":           ["frontend", "ui development", "spa"],
    "Angular":          ["frontend", "enterprise frontend", "spa"],
    "Next.js":          ["frontend", "ssr", "fullstack javascript", "ui development"],
    "TypeScript":       ["frontend", "static typing", "javascript", "type safety"],
    "JavaScript":       ["frontend", "scripting", "web development"],
    "HTML":             ["frontend", "markup", "web development"],
    "CSS":              ["frontend", "styling", "ui development"],
    "Tailwind CSS":     ["frontend", "styling", "ui development", "css framework"],
    "Vite":             ["frontend", "build tooling", "bundler"],
    "Svelte":           ["frontend", "ui development", "component architecture"],
    "Node.js":          ["backend", "server side javascript", "api development"],
    "Python":           ["backend", "scripting", "automation", "data science"],
    "Django":           ["backend", "web framework", "python backend", "mvc"],
    "FastAPI":          ["backend", "api", "python backend", "async", "rest api"],
    "Flask":            ["backend", "web framework", "python backend", "microframework"],
    "Java":             ["backend", "enterprise", "object oriented programming"],
    "Spring Boot":      ["backend", "java backend", "enterprise", "microservices"],
    "Go":               ["backend", "systems programming", "high performance"],
    "Rust":             ["backend", "systems programming", "memory safe"],
    "C#":               ["backend", "enterprise", "microsoft stack"],
    "Docker":           ["devops", "containerization", "deployment", "infrastructure"],
    "Kubernetes":       ["devops", "orchestration", "infrastructure", "deployment",
                         "container management"],
    "AWS":              ["cloud", "infrastructure", "serverless", "devops"],
    "Azure":            ["cloud", "infrastructure", "microsoft cloud"],
    "GCP":              ["cloud", "infrastructure", "google cloud"],
    "Terraform":        ["devops", "infrastructure as code", "cloud provisioning"],
    "CI/CD":            ["devops", "automation", "deployment pipeline",
                         "continuous delivery"],
    "Linux":            ["systems", "server administration", "devops", "infrastructure"],
    "Machine Learning": ["data science", "ai", "ml engineering",
                         "predictive modeling", "statistical learning"],
    "Deep Learning":    ["data science", "ai", "neural networks", "ml"],
    "TensorFlow":       ["deep learning", "ml framework", "ai", "neural networks"],
    "PyTorch":          ["deep learning", "ml framework", "ai", "neural networks"],
    "scikit-learn":     ["machine learning", "ml", "data science", "python ml"],
    "Pandas":           ["data analysis", "data manipulation", "python data"],
    "NumPy":            ["numerical computing", "data science", "python data"],
    "NLP":              ["natural language processing", "text analytics", "ml",
                         "language models"],
    "PostgreSQL":       ["database", "relational database", "sql database"],
    "MySQL":            ["database", "relational database", "sql database"],
    "MongoDB":          ["database", "nosql", "document database"],
    "Redis":            ["database", "caching", "in-memory store"],
    "SQL":              ["database", "data querying", "relational"],
    "Supabase":         ["database", "backend as a service", "postgresql",
                         "real-time database"],
    "Firebase":         ["database", "backend as a service", "real-time database",
                         "nosql"],
    "Git":              ["version control", "collaboration", "software engineering"],
    "Agile":            ["project management", "software methodology", "teamwork"],
    "System Design":    ["architecture", "scalability", "distributed systems"],
    "Testing":          ["quality assurance", "reliability", "software engineering"],
    "Security":         ["application security", "authentication", "compliance"],
    "GraphQL":          ["api", "query language", "backend", "api design"],
    "REST API":         ["api", "web services", "backend", "http"],
    "Microservices":    ["architecture", "distributed systems", "backend",
                         "service oriented"],
}

# ── Category Membership ────────────────────────────────────────────────────────
_CATEGORIES: Dict[str, Set[str]] = {
    "Frontend": {
        "React", "Vue.js", "Angular", "Next.js", "TypeScript", "JavaScript",
        "HTML", "CSS", "Tailwind CSS", "Redux", "GraphQL", "Webpack", "Vite",
        "Svelte",
    },
    "Backend": {
        "Node.js", "Python", "Django", "FastAPI", "Flask", "Java",
        "Spring Boot", "Go", "Rust", "Ruby", "PHP", "C#", "C++",
        "REST API", "Microservices",
    },
    "Database": {
        "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
        "SQLite", "DynamoDB", "SQL", "Supabase", "Firebase",
    },
    "DevOps / Cloud": {
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
        "CI/CD", "GitHub Actions", "Jenkins", "Ansible", "Linux",
        "Vercel", "Nginx",
    },
    "Data & ML": {
        "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
        "scikit-learn", "Pandas", "NumPy", "Data Analysis", "NLP",
        "Computer Vision", "Spark", "Tableau", "Power BI", "Jupyter",
        "Matplotlib",
    },
    "Tools & Practices": {
        "Git", "Jira", "Figma", "Agile", "System Design", "Testing",
        "Security", "Postman",
    },
}

# Build reverse lookup once at module level
_SKILL_TO_CATEGORY: Dict[str, str] = {}
for _cat, _skills in _CATEGORIES.items():
    for _s in _skills:
        _SKILL_TO_CATEGORY[_s] = _cat


def get_skill_category(skill: str) -> str:
    return _SKILL_TO_CATEGORY.get(skill, "Other")


class SkillExtractor:
    """
    Two-stage NLP skill extractor.

    Stage 1 — spaCy EntityRuler:
        Tokenises the normalised text and applies the full pattern graph.
        Multi-word patterns ("github actions", "ci/cd") are handled natively
        because EntityRuler supports phrase patterns.

    Stage 2 — Regex fallback:
        Scans for skills that may survive tokenisation differently
        (version-suffixed tokens, hyphenated forms, slash-separated pairs).
        Uses word-boundary anchors so "rest" doesn't match inside "forest".

    Deduplication:
        Both stages emit canonical names; a set merge removes duplicates.
    """

    def __init__(self):
        self.nlp = spacy.blank("en")
        self._ruler = self._build_ruler()
        self._alias_map = self._build_alias_map()

    def _build_ruler(self):
        ruler = self.nlp.add_pipe("entity_ruler",
                                  config={"overwrite_ents": True})
        patterns = []
        for canonical, aliases in SKILL_ONTOLOGY.items():
            patterns.append({
                "label": "SKILL",
                "pattern": canonical.lower(),
                "id": canonical,
            })
            for alias in aliases:
                patterns.append({
                    "label": "SKILL",
                    "pattern": alias.lower(),
                    "id": canonical,
                })
        ruler.add_patterns(patterns)
        return ruler

    def _build_alias_map(self) -> Dict[str, str]:
        m: Dict[str, str] = {}
        for canonical, aliases in SKILL_ONTOLOGY.items():
            m[canonical.lower()] = canonical
            for alias in aliases:
                m[alias.lower()] = canonical
        return m

    # ── Public API ─────────────────────────────────────────────────────────────

    def extract_skills(self, text: str) -> List[str]:
        """Return sorted list of canonical skill names detected in text."""
        found: Set[str] = set()
        text_lower = text.lower()
        normalised = re.sub(r'[•·▸►▶→\|]', ' ', text_lower)
        normalised = re.sub(r'\s+', ' ', normalised).strip()

        # Stage 1: EntityRuler
        doc = self.nlp(normalised)
        for ent in doc.ents:
            if ent.label_ == "SKILL" and ent.ent_id_:
                found.add(ent.ent_id_)

        # Stage 2: regex fallback
        for alias, canonical in self._alias_map.items():
            pat = r'(?<![a-z0-9])' + re.escape(alias) + r'(?![a-z0-9])'
            if re.search(pat, text_lower):
                found.add(canonical)

        return sorted(found)

    def extract_with_context(self, text: str) -> Dict[str, Dict]:
        """
        Return per-skill metadata dict:
            section   : which resume section the skill first appears in
            frequency : mention count (capped at 10)
            semantic_concepts : concept cluster labels
            category  : high-level domain label
        """
        skills = self.extract_skills(text)
        sections = self._identify_sections(text)
        result: Dict[str, Dict] = {}

        for skill in skills:
            result[skill] = {
                "section":           self._find_section(skill, sections, text),
                "frequency":         self._count_occurrences(skill, text),
                "semantic_concepts": SEMANTIC_CONCEPTS.get(skill, []),
                "category":          get_skill_category(skill),
            }
        return result

    # ── Section detection ──────────────────────────────────────────────────────

    _SECTION_PATTERNS = {
        "Experience":     r'\b(experience|work\s+history|employment|'
                          r'professional\s+background|work\s+experience)\b',
        "Education":      r'\b(education|academic|degree|university|college|'
                          r'bachelor|master|b\.tech|m\.tech)\b',
        "Skills":         r'\b(skills|technical\s+skills|technologies|'
                          r'competencies|proficiencies|tech\s+stack)\b',
        "Projects":       r'\b(projects?|personal\s+projects?|side\s+projects?|'
                          r'portfolio|open.?source)\b',
        "Certifications": r'\b(certifications?|certificates?|credentials?|'
                          r'licenses?|accreditations?)\b',
    }

    def _identify_sections(self, text: str) -> Dict[str, Tuple[int, int]]:
        text_lower = text.lower()
        positions: List[Tuple[int, str]] = []

        for name, pat in self._SECTION_PATTERNS.items():
            m = re.search(pat, text_lower)
            if m:
                positions.append((m.start(), name))

        positions.sort()
        sections: Dict[str, Tuple[int, int]] = {}
        for i, (start, name) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            sections[name] = (start, end)
        return sections

    def _find_section(self, skill: str, sections: Dict[str, Tuple[int, int]],
                      text: str) -> str:
        text_lower = text.lower()
        aliases = [skill.lower()] + [a.lower()
                                     for a in SKILL_ONTOLOGY.get(skill, [])]
        pos = -1
        for alias in aliases:
            idx = text_lower.find(alias)
            if idx != -1:
                pos = idx
                break

        if pos == -1:
            return "Unknown"
        for section, (start, end) in sections.items():
            if start <= pos < end:
                return section
        return "General"

    def _count_occurrences(self, skill: str, text: str) -> int:
        text_lower = text.lower()
        aliases = [skill.lower()] + [a.lower()
                                     for a in SKILL_ONTOLOGY.get(skill, [])]
        count = 0
        for alias in aliases:
            pat = r'(?<![a-z0-9])' + re.escape(alias) + r'(?![a-z0-9])'
            count += len(re.findall(pat, text_lower))
        return min(count, 10)


# ── Module-level singleton ─────────────────────────────────────────────────────
_extractor: SkillExtractor | None = None


def get_extractor() -> SkillExtractor:
    global _extractor
    if _extractor is None:
        _extractor = SkillExtractor()
    return _extractor
