"""
ML role prediction ensemble.

Architecture:
    TF-IDF vectoriser (word 1–3 grams, sublinear TF, 8k features)
        │
        ├── Logistic Regression (L2, lbfgs, C=1.0)   ──┐
        │                                               ├── weighted average → prediction
        └── Random Forest (100 trees, max_depth=12)   ──┘
              60 % LR + 40 % RF

Why two models:
    LR produces well-calibrated probabilities and is interpretable via its
    coefficient matrix — we extract the top TF-IDF features driving each
    prediction to show the user which terms matter.

    RF captures non-linear feature interactions that LR can miss (e.g.,
    the combination of "kubernetes + terraform" being stronger evidence for
    DevOps than either alone).

Training corpus:
    Synthetic resume snippets — 8+ examples per role across 12 role classes.
    Snippets are written to mirror realistic resume language: abbreviations,
    technology spellings, mixed skill density.

Explainability:
    Each prediction returns:
        - top_role, confidence
        - full probability distribution across all 12 roles
        - top_features: TF-IDF terms with highest LR coefficient weight for
          the predicted class that also appear in the input text
        - model_agreement: whether LR and RF independently select the same role
        - lr_prediction / rf_prediction for transparency
"""

import re
import numpy as np
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# ── Training corpus ────────────────────────────────────────────────────────────
# 8–10 diverse snippets per role.
# Deliberately varied: some use verbose descriptions, some are keyword-dense,
# some mention adjacent skills — mirroring real resume heterogeneity.
TRAINING_DATA: List[Tuple[str, str]] = [

    # Full Stack Developer (10)
    ("built full stack web applications using react nodejs express postgresql docker ci cd pipelines aws deployment typescript graphql rest api", "Full Stack Developer"),
    ("developed end to end features react frontend nodejs backend mongodb database docker containerization github actions", "Full Stack Developer"),
    ("full stack engineer react vue nextjs nodejs python flask postgresql redis docker kubernetes cloud aws", "Full Stack Developer"),
    ("designed and implemented spa using react typescript backend node express mysql docker github actions ci cd", "Full Stack Developer"),
    ("full stack developer react angular nodejs express mongodb postgresql docker aws experience microservices", "Full Stack Developer"),
    ("react typescript supabase postgresql node express rest api tailwind css full stack realtime platform vercel", "Full Stack Developer"),
    ("mern stack developer mongodb express react node deployment docker aws ci pipeline rest apis", "Full Stack Developer"),
    ("next js react node js postgresql prisma tailwind css stripe api full stack saas application", "Full Stack Developer"),
    ("built p2p marketplace react typescript tailwind supabase postgresql authentication workflows full stack", "Full Stack Developer"),
    ("react hooks context api nodejs express mysql redis rest apis docker deployment github actions full stack", "Full Stack Developer"),

    # Frontend Developer (9)
    ("frontend developer react typescript html css tailwind redux jest testing responsive design figma", "Frontend Developer"),
    ("ui engineer react hooks context api css modules styled components accessibility wcag javascript es6", "Frontend Developer"),
    ("built interactive dashboards react nextjs typescript tailwind css performance optimization seo lighthouse", "Frontend Developer"),
    ("angular developer typescript rxjs ngrx html5 css3 responsive design unit testing jasmine karma", "Frontend Developer"),
    ("vue.js frontend developer vuex typescript sass jest cypress component testing figma prototyping", "Frontend Developer"),
    ("react developer component library storybook typescript webpack css animations cross browser testing", "Frontend Developer"),
    ("svelte typescript frontend performance web vitals accessibility animation css grid flexbox", "Frontend Developer"),
    ("next js react frontend seo optimization typescript tailwind static site generation incremental regeneration", "Frontend Developer"),
    ("frontend web developer html5 css3 javascript es6 react bootstrap responsive mobile first design", "Frontend Developer"),

    # Backend Developer (9)
    ("backend engineer python django rest framework postgresql redis celery docker aws lambda", "Backend Developer"),
    ("node.js developer express typescript mongodb redis graphql rest api jwt authentication docker microservices", "Backend Developer"),
    ("java spring boot microservices postgresql kafka docker kubernetes rest api junit testing", "Backend Developer"),
    ("python fastapi postgresql sqlalchemy alembic redis celery pytest docker aws lambda serverless", "Backend Developer"),
    ("backend developer golang postgresql grpc microservices docker kubernetes aws high performance", "Backend Developer"),
    ("ruby on rails backend postgresql sidekiq redis rest api rspec docker heroku deployment", "Backend Developer"),
    ("php laravel mysql redis rest api jwt queues jobs docker nginx backend web application", "Backend Developer"),
    ("c# dotnet asp net core postgresql entity framework docker azure rest api unit testing", "Backend Developer"),
    ("python flask postgresql sqlalchemy rest api celery redis unit testing pytest docker backend", "Backend Developer"),

    # Software Engineer (8)
    ("software engineer python java algorithms data structures system design object oriented programming git", "Software Engineer"),
    ("software developer c++ python java design patterns leetcode algorithms distributed systems problem solving", "Software Engineer"),
    ("swe python java javascript algorithms data structures code review git agile unit testing system design", "Software Engineer"),
    ("software engineer backend services python java go scalability reliability observability monitoring logging", "Software Engineer"),
    ("software engineer c# dotnet azure sql server design patterns unit testing ci cd agile", "Software Engineer"),
    ("software engineer python algorithms data structures api design code review git agile pair programming", "Software Engineer"),
    ("junior software engineer python java git agile object oriented programming data structures unit testing", "Software Engineer"),
    ("software engineer full cycle development python go rest api databases docker git agile scrum", "Software Engineer"),

    # Data Scientist (9)
    ("data scientist python pandas numpy scikit-learn tensorflow machine learning statistical modeling a/b testing sql", "Data Scientist"),
    ("machine learning engineer pytorch tensorflow deep learning nlp computer vision python feature engineering pipelines", "Data Scientist"),
    ("data scientist predictive modeling regression classification clustering jupyter notebooks matplotlib seaborn sql", "Data Scientist"),
    ("nlp engineer transformers huggingface spacy bert text classification named entity recognition python", "Data Scientist"),
    ("ml researcher deep learning convolutional neural networks recurrent networks pytorch tensorflow python gpu", "Data Scientist"),
    ("applied ml scientist recommendation systems collaborative filtering python spark distributed training", "Data Scientist"),
    ("data scientist time series forecasting anomaly detection python scikit-learn pandas feature engineering", "Data Scientist"),
    ("ml ops engineer mlflow model deployment kubernetes docker python monitoring model drift", "Data Scientist"),
    ("research scientist nlp language models python pytorch huggingface fine tuning transfer learning", "Data Scientist"),

    # Data Analyst (8)
    ("data analyst sql tableau power bi excel python pandas data visualization reporting dashboards business intelligence", "Data Analyst"),
    ("business intelligence analyst sql server tableau power bi excel pivot tables data warehousing etl", "Data Analyst"),
    ("data analyst sql python pandas matplotlib seaborn statistical analysis kpi reporting stakeholder communication", "Data Analyst"),
    ("analytics engineer dbt sql bigquery looker data pipeline transformation reporting dashboards", "Data Analyst"),
    ("data analyst postgresql excel tableau storytelling insights communication product analytics funnel analysis", "Data Analyst"),
    ("marketing analyst sql google analytics excel data visualization reporting campaign performance roi", "Data Analyst"),
    ("operations analyst sql excel python data cleaning reporting process improvement kpi tracking dashboards", "Data Analyst"),
    ("financial analyst sql excel python pandas financial modeling forecasting variance analysis reporting", "Data Analyst"),

    # DevOps Engineer (9)
    ("devops engineer docker kubernetes helm terraform ansible jenkins ci cd pipeline aws azure linux bash", "DevOps Engineer"),
    ("site reliability engineer sre kubernetes docker prometheus grafana ansible terraform aws python on call", "DevOps Engineer"),
    ("cloud engineer aws ec2 s3 lambda rds ecs eks terraform iam vpc networking security compliance", "DevOps Engineer"),
    ("platform engineer kubernetes helm terraform argocd gitlab ci docker monitoring observability", "DevOps Engineer"),
    ("devops jenkins docker kubernetes aws ansible terraform linux shell scripting python monitoring alerting", "DevOps Engineer"),
    ("infrastructure engineer terraform aws kubernetes docker github actions ci cd linux bash networking", "DevOps Engineer"),
    ("build release engineer jenkins maven gradle docker kubernetes ci cd pipeline artifact management", "DevOps Engineer"),
    ("devsecops engineer security scanning terraform aws kubernetes ci cd sast dast compliance", "DevOps Engineer"),
    ("sre platform engineering kubernetes docker prometheus grafana distributed tracing python golang", "DevOps Engineer"),

    # Cloud Architect (6)
    ("cloud architect aws azure gcp microservices infrastructure security cost optimization enterprise solutions design", "Cloud Architect"),
    ("solutions architect aws certified cloud infrastructure design highly available fault tolerant scalable multi region", "Cloud Architect"),
    ("cloud architect terraform kubernetes aws multi-region disaster recovery security compliance iam networking", "Cloud Architect"),
    ("enterprise architect aws azure well architected framework landing zone security governance cost", "Cloud Architect"),
    ("cloud solutions architect migration lift shift modernization aws azure containers kubernetes serverless", "Cloud Architect"),
    ("aws architect ec2 rds s3 cloudfront lambda vpc security groups iam roles cost optimization", "Cloud Architect"),

    # Product Manager (6)
    ("product manager agile scrum roadmap user research a/b testing analytics prioritization stakeholder communication okrs", "Product Manager"),
    ("pm product strategy okrs user stories jira agile sprint planning product roadmap go to market launch", "Product Manager"),
    ("product manager data driven sql analytics figma user interviews metrics kpi competitive analysis", "Product Manager"),
    ("technical product manager api design developer tools agile backlog grooming user stories acceptance criteria", "Product Manager"),
    ("growth product manager funnel optimization a/b testing analytics sql retention acquisition", "Product Manager"),
    ("product manager saas b2b roadmap prioritization stakeholder management agile scrum okrs metrics", "Product Manager"),

    # QA Engineer (6)
    ("qa engineer selenium cypress jest pytest test automation regression testing ci pipeline jira bug tracking", "QA Engineer"),
    ("quality assurance engineer test plans test cases manual testing automation api testing postman", "QA Engineer"),
    ("sdet test automation framework selenium webdriver python pytest ci cd integration performance testing", "QA Engineer"),
    ("qa automation engineer cypress playwright javascript typescript e2e testing api testing ci cd", "QA Engineer"),
    ("quality engineer test strategy performance testing jmeter load testing security testing automation", "QA Engineer"),
    ("qa lead manual testing test cases regression smoke testing jira confluence agile scrum", "QA Engineer"),

    # Mobile Developer (7)
    ("ios developer swift swiftui xcode core data combine rest api unit testing objective c app store", "Mobile Developer"),
    ("android developer kotlin java android studio jetpack compose room mvvm retrofit coroutines firebase", "Mobile Developer"),
    ("react native developer javascript typescript ios android firebase redux navigation gestures", "Mobile Developer"),
    ("flutter developer dart ios android firebase state management bloc provider animations", "Mobile Developer"),
    ("mobile engineer swift kotlin cross platform react native firebase push notifications analytics", "Mobile Developer"),
    ("ios swift uikit swiftui mvvm coordinator pattern rest api alamofire core data keychain", "Mobile Developer"),
    ("android kotlin mvvm coroutines retrofit room hilt dagger firebase crashlytics", "Mobile Developer"),

    # Security Engineer (6)
    ("security engineer penetration testing owasp vulnerability assessment network security siem splunk python", "Security Engineer"),
    ("cybersecurity analyst threat detection incident response soc firewall ids ips compliance iso 27001", "Security Engineer"),
    ("application security devsecops sast dast owasp secure code review python aws security scanning", "Security Engineer"),
    ("cloud security aws iam scp guard duty macie security hub compliance terraform networking vpc", "Security Engineer"),
    ("red team penetration testing metasploit burp suite kali linux python exploit development", "Security Engineer"),
    ("security operations analyst siem log analysis threat hunting incident response forensics malware analysis", "Security Engineer"),
]

ROLE_LABELS = [
    "Full Stack Developer", "Frontend Developer", "Backend Developer",
    "Software Engineer", "Data Scientist", "Data Analyst",
    "DevOps Engineer", "Cloud Architect", "Product Manager",
    "QA Engineer", "Mobile Developer", "Security Engineer",
]

# Role requirements used for gap analysis
ROLE_REQUIREMENTS: Dict[str, Dict[str, List[str]]] = {
    "Full Stack Developer": {
        "essential": ["React", "Node.js", "PostgreSQL", "REST API", "Git", "Docker"],
        "strong":    ["TypeScript", "CI/CD", "MongoDB", "AWS", "GraphQL"],
        "bonus":     ["Kubernetes", "Redis", "Next.js", "Microservices"],
    },
    "Frontend Developer": {
        "essential": ["React", "JavaScript", "TypeScript", "HTML", "CSS", "Git"],
        "strong":    ["Next.js", "Testing", "Tailwind CSS", "Vite"],
        "bonus":     ["GraphQL", "Redux", "Figma", "Vue.js"],
    },
    "Backend Developer": {
        "essential": ["Python", "Node.js", "PostgreSQL", "REST API", "Git", "Docker"],
        "strong":    ["AWS", "Redis", "CI/CD", "SQL", "Testing"],
        "bonus":     ["Kubernetes", "GraphQL", "MongoDB", "Microservices"],
    },
    "Software Engineer": {
        "essential": ["Python", "Git", "SQL", "Testing", "System Design"],
        "strong":    ["Java", "JavaScript", "Docker", "Agile", "CI/CD"],
        "bonus":     ["AWS", "Go", "Rust"],
    },
    "Data Scientist": {
        "essential": ["Python", "Machine Learning", "Pandas", "NumPy",
                      "SQL", "scikit-learn"],
        "strong":    ["TensorFlow", "PyTorch", "Data Analysis", "Jupyter"],
        "bonus":     ["Spark", "NLP", "Deep Learning", "Computer Vision"],
    },
    "Data Analyst": {
        "essential": ["SQL", "Python", "Data Analysis"],
        "strong":    ["Tableau", "Power BI", "Pandas", "NumPy"],
        "bonus":     ["Machine Learning", "Spark"],
    },
    "DevOps Engineer": {
        "essential": ["Docker", "Kubernetes", "CI/CD", "AWS", "Linux", "Git"],
        "strong":    ["Terraform", "Ansible", "Python", "Jenkins"],
        "bonus":     ["GitHub Actions", "Go"],
    },
    "Cloud Architect": {
        "essential": ["AWS", "Terraform", "Kubernetes", "Security"],
        "strong":    ["Azure", "GCP", "Docker", "CI/CD", "Microservices"],
        "bonus":     ["Go", "Python"],
    },
    "Product Manager": {
        "essential": ["Agile", "Jira"],
        "strong":    ["SQL", "Figma", "Data Analysis"],
        "bonus":     ["Tableau", "Python"],
    },
    "QA Engineer": {
        "essential": ["Testing", "Python", "Git", "CI/CD"],
        "strong":    ["JavaScript", "Docker", "Agile"],
        "bonus":     ["AWS"],
    },
    "Mobile Developer": {
        "essential": ["JavaScript", "TypeScript", "Git", "REST API"],
        "strong":    ["React", "Firebase", "Testing"],
        "bonus":     ["Docker", "CI/CD", "AWS"],
    },
    "Security Engineer": {
        "essential": ["Security", "Linux", "Python", "Git"],
        "strong":    ["AWS", "Docker", "CI/CD", "Testing"],
        "bonus":     ["Kubernetes", "Go"],
    },
}


class RolePredictor:
    """
    Ensemble role classifier: TF-IDF + Logistic Regression + Random Forest.

    Trained on `TRAINING_DATA` at instantiation time (~50 ms).
    Prediction is fast (<5 ms) since it's a simple matrix multiply + tree walk.
    """

    def __init__(self):
        self._le = LabelEncoder()
        self._le.fit(ROLE_LABELS)

        self._vec = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=1,
            max_features=8000,
            sublinear_tf=True,
            analyzer="word",
        )
        self._lr = LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=600, random_state=42,
        )
        self._rf = RandomForestClassifier(
            n_estimators=120, max_depth=14, min_samples_split=2,
            random_state=42, n_jobs=-1,
        )
        self._trained = False
        self._train()

    # ── Training ───────────────────────────────────────────────────────────────

    def _preprocess(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s\./\+#\-]', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    def _train(self):
        texts, labels = zip(*TRAINING_DATA)
        texts = [self._preprocess(t) for t in texts]
        y = self._le.transform(labels)
        X = self._vec.fit_transform(texts)
        self._lr.fit(X, y)
        self._rf.fit(X, y)
        self._trained = True

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, resume_text: str) -> Dict:
        """
        Predict job role from resume text.

        Returns:
            top_role        : str
            confidence      : float (0–1), ensemble probability
            predictions     : [(role, prob)] top-5 sorted descending
            model_agreement : bool — LR and RF agree on #1
            lr_prediction   : str
            rf_prediction   : str
            top_features    : list[str] — TF-IDF terms driving the prediction
            explanation     : str — plain-English summary
        """
        if not self._trained:
            raise RuntimeError("Model not trained")

        cleaned = self._preprocess(resume_text)
        X = self._vec.transform([cleaned])

        lr_p = self._lr.predict_proba(X)[0]
        rf_p = self._rf.predict_proba(X)[0]

        lr_top = int(np.argmax(lr_p))
        rf_top = int(np.argmax(rf_p))

        ensemble = 0.60 * lr_p + 0.40 * rf_p
        sorted_roles = sorted(
            ((self._le.classes_[i], float(ensemble[i]))
             for i in range(len(ensemble))),
            key=lambda x: x[1], reverse=True,
        )

        top_role, top_conf = sorted_roles[0]
        lr_role = self._le.classes_[lr_top]
        rf_role = self._le.classes_[rf_top]

        # Top LR features present in the resume text
        top_class_idx = int(self._le.transform([top_role])[0])
        coefs = self._lr.coef_[top_class_idx]
        feat_names = self._vec.get_feature_names_out()
        top_idx = np.argsort(coefs)[-15:][::-1]
        top_features = [
            feat_names[i] for i in top_idx
            if feat_names[i] in cleaned
        ][:6]

        # Confidence commentary
        if top_conf >= 0.30:
            conf_note = "high confidence"
        elif top_conf >= 0.18:
            conf_note = "moderate confidence"
        else:
            conf_note = "low confidence — resume may span multiple disciplines"

        explanation = (
            f"Predicted '{top_role}' with {top_conf * 100:.0f}% ensemble probability "
            f"({conf_note}). "
            + (f"LR and RF models agree." if lr_role == rf_role
               else f"LR predicted '{lr_role}', RF predicted '{rf_role}'.")
        )

        return {
            "top_role":        top_role,
            "confidence":      round(top_conf, 3),
            "predictions":     sorted_roles[:5],
            "model_agreement": lr_role == rf_role,
            "lr_prediction":   lr_role,
            "rf_prediction":   rf_role,
            "top_features":    top_features,
            "explanation":     explanation,
        }

    def get_role_requirements(self, role: str) -> Dict:
        return ROLE_REQUIREMENTS.get(role, {"essential": [], "strong": [], "bonus": []})


# ── Module-level singleton ─────────────────────────────────────────────────────
_predictor: RolePredictor | None = None


def get_predictor() -> RolePredictor:
    global _predictor
    if _predictor is None:
        _predictor = RolePredictor()
    return _predictor
