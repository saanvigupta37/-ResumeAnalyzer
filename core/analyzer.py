"""
Analysis orchestrator.
Combines skill extraction, semantic matching, and role prediction
into a single coherent analysis result.
"""

import re
from typing import Dict, List, Optional
import pdfplumber

from .skill_extractor import get_extractor, get_skill_category
from .semantic_matcher import get_matcher
from .role_predictor import get_predictor


def extract_text_from_pdf(file) -> str:
    """Extract text from a PDF file object."""
    try:
        with pdfplumber.open(file) as pdf:
            pages = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n".join(pages)
    except Exception as e:
        return ""


def _check_resume_sections(text: str) -> Dict[str, bool]:
    """Detect which standard resume sections are present."""
    text_lower = text.lower()
    return {
        "Contact Info": bool(re.search(r'(email|phone|\@|linkedin|github)', text_lower)),
        "Summary / Objective": bool(re.search(r'(summary|objective|profile|about)', text_lower)),
        "Experience": bool(re.search(r'(experience|work history|employment|position)', text_lower)),
        "Education": bool(re.search(r'(education|degree|university|college|bachelor|master)', text_lower)),
        "Skills": bool(re.search(r'(skills|technologies|technical|competencies|tools)', text_lower)),
        "Projects": bool(re.search(r'(project|portfolio|built|developed|created)', text_lower)),
        "Certifications": bool(re.search(r'(certif|credential|award|license)', text_lower)),
    }


def _compute_resume_quality_score(
    skills: List[str],
    sections: Dict[str, bool],
    word_count: int,
) -> Dict:
    """
    Compute a resume quality score independent of job matching.
    Based on: section completeness, skill depth, length.
    """
    section_score = sum(sections.values()) / len(sections) * 30  # Max 30
    skill_score = min(len(skills) / 20 * 35, 35)  # Max 35, normalized at 20 skills
    length_score = 0
    if 300 <= word_count <= 700:
        length_score = 20
    elif 200 <= word_count < 300 or 700 < word_count <= 900:
        length_score = 15
    elif word_count < 200:
        length_score = 8
    else:
        length_score = 12

    diversity_score = 0
    from .skill_extractor import SkillExtractor
    extractor = get_extractor()
    categories = set(get_skill_category(s) for s in skills)
    diversity_score = min(len(categories) * 3, 15)  # Max 15

    total = section_score + skill_score + length_score + diversity_score
    total = round(min(total, 100))

    breakdown = {
        "Section Completeness": round(section_score),
        "Skill Depth": round(skill_score),
        "Resume Length": round(length_score),
        "Skill Diversity": round(diversity_score),
    }

    return {"score": total, "breakdown": breakdown}


def _generate_ats_recommendations(
    skills: List[str],
    sections: Dict[str, bool],
    resume_text: str,
    role: str,
) -> List[Dict]:
    """Generate specific, actionable resume improvement recommendations."""
    recs = []
    text_lower = resume_text.lower()

    # Section gaps
    if not sections.get("Summary / Objective"):
        recs.append({
            "category": "Structure",
            "priority": "High",
            "suggestion": f"Add a 2–3 line professional summary tailored to {role}.",
            "why": "ATS and recruiters read the summary first. Missing it reduces context.",
        })

    if not sections.get("Projects"):
        recs.append({
            "category": "Content",
            "priority": "High",
            "suggestion": "Add a Projects section with 2–3 concrete examples.",
            "why": "Projects demonstrate practical application of skills, especially for juniors.",
        })

    if not sections.get("Certifications") and role in ("DevOps Engineer", "Cloud Architect", "Data Scientist"):
        recs.append({
            "category": "Content",
            "priority": "Medium",
            "suggestion": f"Consider adding relevant certifications (e.g., AWS, GCP, or role-specific).",
            "why": f"Certifications carry significant weight for {role} roles.",
        })

    # Quantifiable impact
    has_numbers = bool(re.search(r'\d+[%x]|\$\d+|\d+\s*(users|customers|team|engineers|requests)', text_lower))
    if not has_numbers:
        recs.append({
            "category": "Impact",
            "priority": "High",
            "suggestion": "Add quantifiable achievements (e.g., 'Reduced latency by 40%', 'Served 10k daily users').",
            "why": "Metrics make accomplishments concrete and memorable to recruiters.",
        })

    # GitHub / portfolio
    has_github = bool(re.search(r'github\.com|gitlab\.com|portfolio|personal\s+site', text_lower))
    if not has_github:
        recs.append({
            "category": "Visibility",
            "priority": "Medium",
            "suggestion": "Include a GitHub profile or portfolio URL.",
            "why": "Recruiters and engineers verify skills by looking at actual code.",
        })

    # Action verbs
    weak_verbs = ["responsible for", "helped with", "worked on", "involved in", "assisted"]
    found_weak = [v for v in weak_verbs if v in text_lower]
    if found_weak:
        recs.append({
            "category": "Language",
            "priority": "Medium",
            "suggestion": f"Replace passive phrases ({', '.join(found_weak[:2])}) with action verbs (Built, Designed, Led, Implemented).",
            "why": "Strong action verbs signal ownership and make bullet points easier to scan.",
        })

    # Too short
    word_count = len(resume_text.split())
    if word_count < 250:
        recs.append({
            "category": "Length",
            "priority": "Medium",
            "suggestion": "Expand your resume — aim for 350–600 words. You may be underselling yourself.",
            "why": "Very short resumes often lack the context ATS and recruiters need.",
        })
    elif word_count > 900:
        recs.append({
            "category": "Length",
            "priority": "Low",
            "suggestion": "Consider trimming to 1–2 pages. Focus on the most relevant recent experience.",
            "why": "Recruiters spend ~7 seconds on an initial scan. Brevity helps.",
        })

    # Sort by priority
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recs.sort(key=lambda x: priority_order.get(x["priority"], 3))

    return recs[:6]  # Return top 6 recommendations


def analyze_resume_only(resume_text: str) -> Dict:
    """
    Full analysis of a resume without a job description.
    Returns: role prediction, skill analysis, quality score, recommendations.
    """
    extractor = get_extractor()
    predictor = get_predictor()

    # Extract skills
    skill_details = extractor.extract_with_context(resume_text)
    skills = list(skill_details.keys())

    # Categorize skills
    skill_by_category: Dict[str, List[str]] = {}
    for skill, meta in skill_details.items():
        cat = meta["category"]
        skill_by_category.setdefault(cat, []).append(skill)

    # Predict role
    prediction = predictor.predict(resume_text)

    # Get role requirements for top predicted role
    top_role = prediction.get("top_role", "Software Engineer")
    requirements = predictor.get_role_requirements(top_role)

    # Missing skills vs role requirements
    all_req_skills = (
        requirements.get("essential", []) +
        requirements.get("strong", [])
    )
    missing_from_role = [s for s in all_req_skills if s not in skills][:8]

    # Resume sections
    sections = _check_resume_sections(resume_text)
    word_count = len(resume_text.split())

    # Quality score
    quality = _compute_resume_quality_score(skills, sections, word_count)

    # Recommendations
    recommendations = _generate_ats_recommendations(skills, sections, resume_text, top_role)

    return {
        "skills": skills,
        "skill_details": skill_details,
        "skill_by_category": skill_by_category,
        "prediction": prediction,
        "top_role": top_role,
        "requirements": requirements,
        "missing_from_role": missing_from_role,
        "sections": sections,
        "word_count": word_count,
        "quality": quality,
        "recommendations": recommendations,
        "has_jd": False,
    }


def analyze_with_jd(resume_text: str, jd_text: str) -> Dict:
    """
    Full analysis comparing resume against a job description.
    Combines resume analysis with semantic JD matching.
    """
    # Start with base resume analysis
    base = analyze_resume_only(resume_text)

    extractor = get_extractor()
    matcher = get_matcher()

    # Extract JD skills
    jd_skills = extractor.extract_skills(jd_text)

    # Semantic matching
    match_result = matcher.compute_match(
        resume_text=resume_text,
        jd_text=jd_text,
        resume_skills=base["skills"],
        jd_skills=jd_skills,
    )

    # Skill gap analysis with learning recommendations
    gap_analysis = matcher.skill_gap_analysis(
        missing_skills=match_result["missing_skills"],
        target_role=base["top_role"],
    )

    return {
        **base,
        "has_jd": True,
        "jd_skills": jd_skills,
        "match": match_result,
        "gap_analysis": gap_analysis,
    }
