# ============================================================
# HIREAI — JOB INTELLIGENCE SYSTEM  |  logic.py  (v5)
# ============================================================
# Modules:
#   1 — Resume Analyzer        (process_resume / extract_features)
#   2 — Profile Builder        (build_profile)  ← KNN job matching
#   3 — Skill Gap Checker      (skill_gap_analysis)  ← token-based matching
#   4 — Job Quality Evaluator  (evaluate_job_quality) ← Linear Regression scoring
#   5 — Career Growth Sim      (predict_career_growth + predict_career_readiness) ← Logistic Regression
#   6 — Career Path            (find_career_path via BFS)  ← 80+ node graph
#   7 — Career Agent           (career_agent)  ← Decision Tree phase classifier
#   8 — Search Visualizer      (run_search_visualizer) ← 6 algorithms
# ============================================================

from __future__ import annotations
import re
import json
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# SKILL SYSTEM
# ============================================================

ALL_SKILLS: list[str] = [
    "Python", "JavaScript", "Java", "C++", "SQL",
    "React", "Node.js", "Machine Learning", "Deep Learning",
    "Data Analysis", "Cloud (AWS/GCP)", "Docker", "Git",
    "Communication", "Leadership", "Management", "Agile/Scrum",
    "Figma/Design", "Statistics", "NLP",
    "TypeScript", "Rust", "Go", "Kotlin", "Swift",
    "Kubernetes", "Terraform", "Spark", "Hadoop", "Kafka",
    "LangChain", "GenAI", "Blockchain", "Cybersecurity",
    "Networking", "Linux", "FastAPI", "Django", "Flask",
    "GraphQL", "Redis", "MongoDB", "PostgreSQL",
    "Finance", "Healthcare", "Legal", "Education",
    "Product Strategy", "UX Research", "A/B Testing",
    "Solidity",
]

SKILL_KEYWORDS: dict[str, list[str]] = {
    "Python":           ["python"],
    "JavaScript":       ["javascript", "js", "node", "react", "vue", "angular"],
    "Java":             ["java"],
    "C++":              ["c++", "cpp"],
    "SQL":              ["sql", "mysql", "postgresql", "postgres", "sqlite"],
    "React":            ["react", "reactjs", "react.js"],
    "Node.js":          ["node.js", "nodejs", "express"],
    "Machine Learning": ["machine learning", "ml model", "sklearn", "scikit"],
    "Deep Learning":    ["deep learning", "neural network", "tensorflow", "pytorch", "keras"],
    "Data Analysis":    ["data analysis", "data analytics", "pandas", "numpy", "matplotlib"],
    "Cloud (AWS/GCP)":  ["aws", "gcp", "azure", "cloud", "s3", "ec2", "lambda"],
    "Docker":           ["docker", "container"],
    "Kubernetes":       ["kubernetes", "k8s"],
    "Git":              ["git", "github", "gitlab", "version control"],
    "Communication":    ["communication", "presentation", "stakeholder"],
    "Leadership":       ["leadership", "lead", "mentor", "team lead"],
    "Management":       ["management", "manager", "managing", "managed team"],
    "Agile/Scrum":      ["agile", "scrum", "sprint", "kanban", "jira"],
    "Figma/Design":     ["figma", "design", "ui/ux", "wireframe", "prototype"],
    "Statistics":       ["statistics", "statistical", "hypothesis", "regression"],
    "NLP":              ["nlp", "natural language", "text classification", "transformers", "bert"],
    "LangChain":        ["langchain", "langgraph", "llm", "llmops"],
    "GenAI":            ["genai", "generative ai", "gpt", "llm", "openai", "anthropic"],
    "Blockchain":       ["blockchain", "solidity", "web3", "ethereum", "smart contract"],
    "Cybersecurity":    ["cybersecurity", "security", "penetration testing", "soc", "siem"],
    "Networking":       ["networking", "tcp/ip", "dns", "firewall", "vpn"],
    "Linux":            ["linux", "bash", "shell", "unix"],
    "FastAPI":          ["fastapi"],
    "Django":           ["django"],
    "Flask":            ["flask"],
    "TypeScript":       ["typescript", "ts"],
    "Go":               ["golang", " go "],
    "Rust":             ["rust"],
    "Kotlin":           ["kotlin"],
    "Swift":            ["swift"],
    "GraphQL":          ["graphql"],
    "Redis":            ["redis"],
    "MongoDB":          ["mongodb", "mongo"],
    "PostgreSQL":       ["postgresql", "postgres"],
    "Spark":            ["spark", "pyspark"],
    "Terraform":        ["terraform", "iac", "infrastructure as code"],
    "Kafka":            ["kafka"],
    "UX Research":      ["ux research", "user research", "usability"],
    "A/B Testing":      ["a/b testing", "experimentation", "ab test"],
    "Product Strategy": ["product strategy", "product roadmap", "okr"],
    "Finance":          ["finance", "financial", "accounting", "banking"],
    "Healthcare":       ["healthcare", "clinical", "medical", "biomedical"],
    "Legal":            ["legal", "law", "compliance", "litigation"],
    "Education":        ["education", "teaching", "curriculum", "learning"],
    "Solidity":         ["solidity"],
}

DOMAIN_SKILL_MAP: dict[str, list[str]] = {
    "technical":  ["Python", "JavaScript", "Java", "C++", "SQL", "Machine Learning",
                   "Deep Learning", "Docker", "Cloud (AWS/GCP)", "NLP", "TypeScript",
                   "Go", "Rust", "FastAPI", "Django", "Flask", "GraphQL", "Redis",
                   "MongoDB", "Spark", "Kafka", "Kubernetes", "Terraform", "LangChain", "GenAI",
                   "Blockchain", "Solidity", "Swift", "Kotlin"],
    "devops":     ["Docker", "Kubernetes", "Terraform", "Cloud (AWS/GCP)", "Linux",
                   "Networking", "Git", "Python"],
    "management": ["Management", "Leadership", "Communication", "Agile/Scrum", "Product Strategy"],
    "data":       ["SQL", "Data Analysis", "Statistics", "Machine Learning", "Python",
                   "Spark", "Kafka", "MongoDB", "NLP", "A/B Testing"],
    "design":     ["Figma/Design", "Communication", "UX Research"],
    "marketing":  ["Data Analysis", "Communication", "SQL", "A/B Testing"],
    "security":   ["Cybersecurity", "Networking", "Linux", "Python", "Docker", "Cloud (AWS/GCP)"],
    "finance":    ["Finance", "SQL", "Data Analysis", "Statistics", "Python"],
    "healthcare": ["Healthcare", "Python", "Statistics", "Data Analysis", "SQL"],
    "legal":      ["Legal", "Communication", "Data Analysis"],
    "education":  ["Education", "Communication", "Leadership"],
}


# ============================================================
# JOB DATABASE — loads from jobs.json (100+ roles)
# Falls back to a minimal built-in dict if file is missing.
# ============================================================

def _load_job_db() -> dict:
    search_paths = [
        "jobs.json",
        os.path.join(os.path.dirname(__file__), "jobs.json"),
    ]
    for path in search_paths:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return _minimal_fallback_db()


def _minimal_fallback_db() -> dict:
    """Minimal fallback — used only when jobs.json is not found."""
    return {
        "Software Engineer":    {"skills": ["Python", "JavaScript", "Git"],                                  "min_exp": 1, "domain": "technical", "avg_salary_lpa": 12},
        "ML Engineer":          {"skills": ["Python", "Machine Learning", "Deep Learning"],                   "min_exp": 2, "domain": "technical", "avg_salary_lpa": 18},
        "Data Analyst":         {"skills": ["SQL", "Data Analysis", "Statistics"],                           "min_exp": 1, "domain": "data",      "avg_salary_lpa": 8},
        "Data Scientist":       {"skills": ["Python", "Machine Learning", "Statistics", "SQL"],              "min_exp": 2, "domain": "data",      "avg_salary_lpa": 16},
        "DevOps Engineer":      {"skills": ["Docker", "Kubernetes", "Cloud (AWS/GCP)", "Git", "Terraform"],  "min_exp": 2, "domain": "devops",    "avg_salary_lpa": 16},
        "UI/UX Designer":       {"skills": ["Figma/Design", "Communication", "UX Research"],                 "min_exp": 1, "domain": "design",    "avg_salary_lpa": 9},
        "Product Manager":      {"skills": ["Communication", "Management", "Agile/Scrum", "Product Strategy"], "min_exp": 3, "domain": "management", "avg_salary_lpa": 18},
        "Cybersecurity Analyst":{"skills": ["Cybersecurity", "Networking", "Linux"],                         "min_exp": 1, "domain": "security",  "avg_salary_lpa": 10},
        "Engineering Manager":  {"skills": ["Leadership", "Management", "Agile/Scrum"],                      "min_exp": 6, "domain": "management", "avg_salary_lpa": 30},
        "CTO":                  {"skills": ["Leadership", "Management", "Cloud (AWS/GCP)", "Product Strategy"], "min_exp": 12, "domain": "management", "avg_salary_lpa": 80},
    }


JOB_DB: dict = _load_job_db()


# ============================================================
# ML MODELS — trained once at import time
# ============================================================

# ── Module 2 : KNN Job Matcher ────────────────────────────
def _build_knn_model():
    """
    Represent every job in JOB_DB as a binary ALL_SKILLS vector.
    Fit a NearestNeighbors model so recommend_jobs() can rank by
    skill-space proximity instead of a hand-crafted formula.
    """
    skill_index = {s: i for i, s in enumerate(ALL_SKILLS)}
    titles = list(JOB_DB.keys())
    X = np.zeros((len(titles), len(ALL_SKILLS)), dtype=np.float32)
    for i, title in enumerate(titles):
        for skill in JOB_DB[title].get("skills", []):
            if skill in skill_index:
                X[i, skill_index[skill]] = 1.0
    model = NearestNeighbors(n_neighbors=min(10, len(titles)), metric="euclidean")
    model.fit(X)
    return model, titles, skill_index

_KNN_MODEL, _KNN_TITLES, _SKILL_INDEX = _build_knn_model()


# ── Module 4 : Linear Regression Quality Scorer ───────────
def _train_quality_regressor() -> LinearRegression:
    """
    Train LinearRegression on 400 synthetic job-quality samples so the
    model *learns* the contribution of each dimension rather than using
    hard-coded weights.  Ground-truth scores are generated from domain
    knowledge with added Gaussian noise to give the model real variance.
    """
    random.seed(42)
    np.random.seed(42)
    X, y = [], []
    for _ in range(400):
        sal  = random.uniform(1, 50)
        g    = random.randint(1, 5)
        wl   = random.randint(1, 5)
        loc  = random.randint(1, 5)
        sal_s = min(sal / 30, 1.0) * 100
        g_s   = (g  / 5) * 100
        wl_s  = (wl / 5) * 100
        loc_s = (loc / 5) * 100
        score = 0.40 * sal_s + 0.25 * g_s + 0.20 * wl_s + 0.15 * loc_s
        X.append([sal_s, g_s, wl_s, loc_s])
        y.append(float(np.clip(score + random.gauss(0, 2.5), 0, 100)))
    reg = LinearRegression()
    reg.fit(X, y)
    return reg

_QUALITY_REGRESSOR = _train_quality_regressor()


# ── Module 5 : Logistic Regression Readiness Classifier ───
def _train_readiness_classifier() -> LogisticRegression:
    """
    Train LogisticRegression to answer:
    'Will this person reach target_score in the given months?'
    Features : [current_score, learning_rate, consistency, months, target_score]
    Label    : 1 = will reach, 0 = will not reach
    """
    random.seed(42)
    X, y = [], []
    for _ in range(600):
        cur     = random.uniform(10, 90)
        lr      = random.uniform(0.5, 3.0)
        con     = random.uniform(0.3, 1.0)
        months  = random.randint(3, 24)
        target  = random.uniform(cur + 5, 100)
        score   = cur
        for _m in range(months):
            score = min(100.0, score + max(0.5, min(5.0, lr * con)))
        X.append([cur, lr, con, months, target])
        y.append(1 if score >= target else 0)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X, y)
    return clf

_READINESS_CLF = _train_readiness_classifier()


# ── Module 7 : Decision Tree Phase Classifier ─────────────
def _train_phase_classifier() -> tuple[DecisionTreeClassifier, list[str]]:
    """
    Train a DecisionTreeClassifier to assign a career phase
    (Beginner / Intermediate / Advanced / Expert) from:
      [matched_count, missing_count, total_required,
       user_skill_count, match_pct]
    Replaces the brittle if-else chain in career_agent().
    """
    X, y = [], []
    for total in range(1, 12):
        for matched in range(0, total + 1):
            missing    = total - matched
            match_pct  = (matched / total) * 100
            phase = (
                "Beginner"     if missing > 5 else
                "Intermediate" if missing > 2 else
                "Advanced"     if missing > 0 else
                "Expert"
            )
            for user_count in range(1, 25):
                X.append([matched, missing, total, user_count, match_pct])
                y.append(phase)
    clf = DecisionTreeClassifier(max_depth=6, random_state=42)
    clf.fit(X, y)
    return clf

_PHASE_CLF = _train_phase_classifier()


# Legacy flat dict (backward compatibility for dropdown-style UI)
JOB_REQUIREMENTS: dict[str, dict] = {
    "ml":          {"label": "ML Engineer",           "skills": ["Python", "Machine Learning", "Deep Learning", "Statistics", "NLP", "Cloud (AWS/GCP)"]},
    "fullstack":   {"label": "Full Stack Developer",  "skills": ["JavaScript", "React", "Node.js", "SQL", "Docker", "Git"]},
    "data":        {"label": "Data Analyst",          "skills": ["SQL", "Data Analysis", "Statistics", "Python", "Communication"]},
    "pm":          {"label": "Product Manager",       "skills": ["Communication", "Management", "Agile/Scrum", "Data Analysis", "Product Strategy"]},
    "devops":      {"label": "DevOps Engineer",       "skills": ["Docker", "Kubernetes", "Cloud (AWS/GCP)", "Git", "Terraform"]},
    "designer":    {"label": "UI/UX Designer",        "skills": ["Figma/Design", "Communication", "Agile/Scrum", "UX Research"]},
    "ai_engineer": {"label": "AI Engineer",           "skills": ["Python", "Deep Learning", "LangChain", "GenAI", "Cloud (AWS/GCP)"]},
    "security":    {"label": "Cybersecurity Analyst", "skills": ["Cybersecurity", "Networking", "Linux", "Python"]},
}

INTERVIEW_QUESTION_BANK: dict[str, list[str]] = {
    "Python":           ["Explain Python decorators with an example.",
                         "What is the difference between a list and a tuple?"],
    "Machine Learning": ["Explain overfitting vs underfitting.",
                         "What is cross-validation and why is it used?"],
    "Deep Learning":    ["What is backpropagation?",
                         "Explain the difference between CNN and RNN."],
    "SQL":              ["What are the types of JOINs in SQL?",
                         "What is the difference between WHERE and HAVING?"],
    "Communication":    ["Describe a conflict you resolved professionally.",
                         "How do you handle critical feedback?"],
    "Leadership":       ["Describe your leadership style.",
                         "How do you handle a team failing to meet a deadline?"],
    "Docker":           ["What is the difference between an image and a container?",
                         "How do Docker volumes work?"],
    "JavaScript":       ["Explain event loop in JavaScript.",
                         "What is the difference between == and ===?"],
    "Data Analysis":    ["How do you handle missing values in a dataset?",
                         "Explain the difference between correlation and causation."],
    "Statistics":       ["What is the Central Limit Theorem?",
                         "Explain p-value in hypothesis testing."],
    "NLP":              ["Explain TF-IDF.",
                         "What are transformer models and how do they work?"],
    "Management":       ["How do you prioritize tasks for your team?",
                         "Describe a time you managed a difficult project."],
    "LangChain":        ["How does a RAG pipeline work?",
                         "What is the difference between LangChain agents and chains?"],
    "GenAI":            ["What are the key risks of deploying an LLM in production?",
                         "How do you evaluate the quality of a generative AI system?"],
    "Cybersecurity":    ["Explain the OWASP Top 10.",
                         "What is the difference between IDS and IPS?"],
    "Kubernetes":       ["How does Kubernetes handle service discovery?",
                         "What is the role of etcd in a Kubernetes cluster?"],
    "Cloud (AWS/GCP)":  ["What is the difference between IaaS, PaaS, and SaaS?",
                         "How would you architect a highly available web application on AWS?"],
    "Blockchain":       ["What is the difference between a public and private blockchain?",
                         "How do smart contracts work?"],
    "Finance":          ["How do you calculate NPV and when would you use it?",
                         "Explain the difference between systematic and unsystematic risk."],
    "Product Strategy": ["How do you prioritise a product backlog?",
                         "Describe how you would define an OKR for a new feature."],
}


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class ResumeFeatures:
    skills: list[str]
    experience_score: int          # 0–3
    raw_text: str = ""


@dataclass
class JobMatch:
    title: str
    score: float                   # 0–100
    category: str
    avg_salary_lpa: float = 0.0


@dataclass
class ProfileResult:
    skills: list[str]
    domain: str
    recommended_jobs: list[JobMatch]
    interview_questions: list[str]


@dataclass
class GapResult:
    target_role: str
    match_score: int               # 0–100
    skills_have: list[str]
    skills_missing: list[str]
    is_ready: bool


@dataclass
class QualityResult:
    verdict: str
    score: int
    overall_pct: int
    breakdown: dict


@dataclass
class GrowthPoint:
    month: int
    skill_score: float


@dataclass
class GrowthResult:
    trajectory: list[GrowthPoint]
    final_score: float
    total_gain: float
    avg_monthly_gain: float


# ============================================================
# MODULE 1 — RESUME ANALYZER
# ============================================================

def process_resume_file(file_path: str) -> str:
    """Extract text from an image resume (PNG / JPG / JPEG / WEBP / BMP)."""
    if not file_path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        raise ValueError(f"Unsupported file format: {file_path}. Only image files are accepted.")
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(file_path)
        return pytesseract.image_to_string(img).strip()
    except ImportError:
        raise RuntimeError("Install pytesseract and Pillow to parse image resumes.")

def detect_skills_from_text(text: str) -> list[str]:
    text_lower = text.lower()
    found: list[str] = []
    for skill, keywords in SKILL_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            if skill not in found:
                found.append(skill)
    candidates = re.findall(r'\b[A-Z][a-zA-Z0-9+#.]{2,}\b', text)
    stop_words = {"The", "And", "For", "With", "This", "That", "From", "Have",
                  "Are", "Was", "Were", "Has", "Had", "Will", "Can", "May",
                  "Our", "Your", "Their", "Also", "When", "Where", "Which"}
    for word in candidates:
        if word not in stop_words and word not in found and len(found) < 30:
            found.append(word)
    return found if found else ["Python", "Communication", "Git"]


def extract_features(resume_text: str) -> ResumeFeatures:
    lower = resume_text.lower()
    detected_skills = detect_skills_from_text(resume_text)
    experience_score = 0
    if any(w in lower for w in ["intern", "internship"]):
        experience_score += 1
    if "project" in lower:
        experience_score += 1
    if any(w in lower for w in ["lead", "led", "managed", "senior"]):
        experience_score += 1
    return ResumeFeatures(
        skills=detected_skills,
        experience_score=min(experience_score, 3),
        raw_text=resume_text,
    )


def detect_domain(skills: list[str]) -> str:
    counts = {domain: 0 for domain in DOMAIN_SKILL_MAP}
    for skill in skills:
        for domain, domain_skills in DOMAIN_SKILL_MAP.items():
            if skill in domain_skills:
                counts[domain] += 1
    if not any(counts.values()):
        return "technical"
    return max(counts, key=lambda d: counts[d])


# ============================================================
# MODULE 2 — PROFILE BUILDER
# ============================================================

def calculate_job_fit(user_skills: list[str], experience_score: int, job: dict) -> tuple[float, str]:
    required = job["skills"]
    if not required:
        return 0.0, "Low Match"
    matched = set(user_skills) & set(required)
    skill_score = len(matched) / max(len(required), 1)
    bonus = 0.0
    for us in user_skills:
        for rs in required:
            if us.lower() in rs.lower() or rs.lower() in us.lower():
                bonus += 0.05
    skill_score = min(1.0, skill_score + bonus)
    exp_score = min(experience_score / 3, 1.0)
    final = round((0.75 * skill_score + 0.25 * exp_score) * 100, 2)
    category = (
        "Highly Suitable"     if final > 75 else
        "Moderately Suitable" if final > 50 else
        "Low Match"
    )
    return final, category


def recommend_jobs(user_skills: list[str], experience_score: int, domain: str, top_n: int = 5) -> list[JobMatch]:
    """
    KNN-based job recommendation (Module 2 — CD: K-Nearest Neighbor).

    Encodes the user's skills as a binary ALL_SKILLS vector and finds the
    K nearest jobs in skill-space using Euclidean distance.  Experience
    score adds a small bonus so seniority is still respected.
    """
    # Build user vector
    user_vec = np.zeros((1, len(ALL_SKILLS)), dtype=np.float32)
    for skill in user_skills:
        if skill in _SKILL_INDEX:
            user_vec[0, _SKILL_INDEX[skill]] = 1.0

    distances, indices = _KNN_MODEL.kneighbors(user_vec)

    # Convert KNN distances to match scores (closer = higher score)
    max_dist = float(np.sqrt(len(ALL_SKILLS)))  # worst-case distance
    scored: list[JobMatch] = []
    for dist, idx in zip(distances[0], indices[0]):
        title  = _KNN_TITLES[idx]
        meta   = JOB_DB[title]
        # Only keep jobs in the right domain (fall back to all if domain not found)
        if meta.get("domain", "technical") != domain:
            continue
        knn_score  = round((1 - dist / max_dist) * 100 * 0.75 + (experience_score / 3) * 25, 2)
        knn_score  = min(100.0, knn_score)
        category   = (
            "Highly Suitable"     if knn_score > 75 else
            "Moderately Suitable" if knn_score > 50 else
            "Low Match"
        )
        scored.append(JobMatch(title=title, score=knn_score, category=category,
                               avg_salary_lpa=meta.get("avg_salary_lpa", 0.0)))

    # Fallback: if domain filter left nothing, use all KNN results
    if not scored:
        for dist, idx in zip(distances[0], indices[0]):
            title = _KNN_TITLES[idx]
            meta  = JOB_DB[title]
            knn_score = round((1 - dist / max_dist) * 100 * 0.75 + (experience_score / 3) * 25, 2)
            knn_score = min(100.0, knn_score)
            category  = (
                "Highly Suitable"     if knn_score > 75 else
                "Moderately Suitable" if knn_score > 50 else
                "Low Match"
            )
            scored.append(JobMatch(title=title, score=knn_score, category=category,
                                   avg_salary_lpa=meta.get("avg_salary_lpa", 0.0)))

    scored.sort(key=lambda j: j.score, reverse=True)
    return scored[:top_n]


def generate_interview_questions(skills: list[str], domain: str, max_questions: int = 5) -> list[str]:
    questions: list[str] = []
    for skill in skills:
        if skill in INTERVIEW_QUESTION_BANK:
            questions.extend(INTERVIEW_QUESTION_BANK[skill])
    if not questions:
        fallbacks = {
            "technical":  ["Walk me through a technical project you built end-to-end.",
                           "What technologies are you most confident in?"],
            "devops":     ["How do you approach zero-downtime deployments?",
                           "Describe your on-call incident response process."],
            "management": ["Describe a time you led a team through uncertainty.",
                           "How do you handle competing priorities?"],
            "data":       ["Explain how you approach a new dataset.",
                           "Describe a data-driven decision you helped make."],
            "design":     ["Walk me through your design process.",
                           "How do you handle conflicting feedback from stakeholders?"],
            "marketing":  ["Describe a growth experiment you ran.",
                           "How do you measure campaign effectiveness?"],
            "security":   ["How would you respond to a data breach?",
                           "What does a vulnerability assessment process look like?"],
            "finance":    ["How do you evaluate investment risk?",
                           "Walk me through a DCF model."],
            "healthcare": ["How do you ensure data quality in clinical datasets?",
                           "Describe a healthcare analytics project you worked on."],
        }
        questions = fallbacks.get(domain, fallbacks["technical"])
    return list(dict.fromkeys(questions))[:max_questions]


def build_profile(skills: list[str], years_of_experience: int, domain: str) -> ProfileResult:
    exp_score = (
        3 if years_of_experience >= 10 else
        2 if years_of_experience >= 5  else
        1 if years_of_experience >= 2  else
        0
    )
    jobs = recommend_jobs(skills, exp_score, domain)
    questions = generate_interview_questions(skills, domain)
    return ProfileResult(skills=skills, domain=domain, recommended_jobs=jobs, interview_questions=questions)


def run_resume_pipeline(file_path: str) -> ProfileResult:
    text = process_resume_file(file_path)
    features = extract_features(text)
    domain = detect_domain(features.skills)
    jobs = recommend_jobs(features.skills, features.experience_score, domain)
    questions = generate_interview_questions(features.skills, domain)
    return ProfileResult(skills=features.skills, domain=domain, recommended_jobs=jobs, interview_questions=questions)


# ============================================================
# MODULE 3 — SKILL GAP CHECKER  (token-based matching)
# ============================================================

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r'\w+', text.lower()))


def skill_gap_analysis(user_skills: list[str], target_role: str) -> GapResult:
    required_skills: list[str] = []
    label = target_role

    # 1. Exact key
    if target_role in JOB_DB:
        required_skills = JOB_DB[target_role]["skills"]

    # 2. Case-insensitive exact
    if not required_skills:
        for title, meta in JOB_DB.items():
            if title.lower() == target_role.lower():
                required_skills = meta["skills"]
                label = title
                break

    # 3. Legacy dict
    if not required_skills and target_role.lower() in JOB_REQUIREMENTS:
        req = JOB_REQUIREMENTS[target_role.lower()]
        required_skills = req["skills"]
        label = req["label"]

    # 4. Token overlap (fixes "Designer" → "UI/UX Designer")
    if not required_skills:
        target_tokens = _tokenize(target_role)
        best_overlap = 0
        for title, meta in JOB_DB.items():
            overlap = len(target_tokens & _tokenize(title))
            if overlap > best_overlap:
                best_overlap = overlap
                required_skills = meta["skills"]
                label = title
        if best_overlap == 0:
            required_skills = []

    # 5. Substring fallback
    if not required_skills:
        target_lower = target_role.lower()
        for title, meta in JOB_DB.items():
            if target_lower in title.lower() or title.lower() in target_lower:
                required_skills = meta["skills"]
                label = title
                break

    if not required_skills:
        return GapResult(target_role=target_role, match_score=0,
                         skills_have=[], skills_missing=[], is_ready=False)

    have    = [s for s in user_skills if s in required_skills]
    missing = [s for s in required_skills if s not in user_skills]
    match_score = round((len(have) / len(required_skills)) * 100) if required_skills else 0
    return GapResult(target_role=label, match_score=match_score,
                     skills_have=have, skills_missing=missing, is_ready=(len(missing) == 0))


# ============================================================
# MODULE 4 — JOB QUALITY EVALUATOR  (6-tier)
# ============================================================

def evaluate_job_quality(
    salary_lpa: float,
    growth_rating: int,
    work_life_rating: int,
    location_rating: int,
) -> QualityResult:
    """
    Module 4 — Job Quality Evaluator (CD: Linear Regression).

    Converts raw inputs to 0-100 feature scores, then feeds them into a
    trained LinearRegression model whose weights were *learned* from
    synthetic labelled data — replacing the old hand-coded formula.
    """
    salary_score = min(salary_lpa / 30, 1.0) * 100
    growth_score = (growth_rating  / 5) * 100
    work_score   = (work_life_rating / 5) * 100
    loc_score    = (location_rating / 5) * 100

    # Linear Regression prediction
    X = np.array([[salary_score, growth_score, work_score, loc_score]])
    overall = int(np.clip(round(_QUALITY_REGRESSOR.predict(X)[0]), 0, 100))

    verdict = (
        "Outstanding" if overall >= 90 else
        "Excellent"   if overall >= 75 else
        "Good"        if overall >= 60 else
        "Average"     if overall >= 45 else
        "Bad"         if overall >= 30 else
        "Worst"
    )
    learned_w = _QUALITY_REGRESSOR.coef_
    breakdown = {
        "salary_score":    round(salary_score),
        "growth_score":    round(growth_score),
        "work_life_score": round(work_score),
        "location_score":  round(loc_score),
        "lr_weights":      {
            "salary":    round(float(learned_w[0]), 3),
            "growth":    round(float(learned_w[1]), 3),
            "work_life": round(float(learned_w[2]), 3),
            "location":  round(float(learned_w[3]), 3),
        },
    }
    return QualityResult(verdict=verdict, score=overall, overall_pct=overall, breakdown=breakdown)


# ============================================================
# MODULE 5 — CAREER GROWTH SIMULATOR
# ============================================================

def predict_career_growth(
    current_score: float,
    learning_rate: float,
    consistency: float,
    months: int,
) -> GrowthResult:
    trajectory: list[GrowthPoint] = []
    score = float(current_score)
    for month in range(1, months + 1):
        improvement = max(0.5, min(5.0, learning_rate * consistency))
        score = min(100.0, score + improvement)
        trajectory.append(GrowthPoint(month=month, skill_score=round(score, 2)))
    final_score = trajectory[-1].skill_score if trajectory else current_score
    total_gain  = round(final_score - current_score, 2)
    avg_monthly = round(total_gain / months, 2) if months > 0 else 0.0
    return GrowthResult(trajectory=trajectory, final_score=final_score,
                        total_gain=total_gain, avg_monthly_gain=avg_monthly)


def predict_career_readiness(
    current_score: float,
    learning_rate: float,
    consistency: float,
    months: int,
    target_score: float = 80.0,
) -> dict:
    """
    Module 5 — Career Readiness Predictor (CD: Logistic Regression).

    Uses a trained LogisticRegression classifier to predict whether the
    user will reach their target skill score within the given timeframe.

    Returns will_reach_target (bool), probability (%), and target_score.
    """
    X = np.array([[current_score, learning_rate, consistency, months, target_score]])
    prob       = float(_READINESS_CLF.predict_proba(X)[0][1])
    will_reach = bool(_READINESS_CLF.predict(X)[0])
    return {
        "will_reach_target": will_reach,
        "probability":       round(prob * 100, 1),
        "target_score":      target_score,
        "model":             "Logistic Regression",
    }


# ============================================================
# MODULE 6 — CAREER PATH  (BFS on 80+ node graph)
#
# Graph covers ALL domains:
#   Technical • DevOps/Cloud • Data/ML/AI • Management • Design
#   Security • Finance • Healthcare • Legal • Education • Marketing
#   Blockchain • Gaming/AR • Emerging (MLOps, AI Safety, etc.)
# ============================================================

CAREER_GRAPH: dict[str, list[str]] = {

    # ── Technical — Junior → Senior ────────────────────────────
    "Junior Developer":           ["Software Engineer", "Jr. Data Engineer"],
    "Jr. Data Engineer":          ["Data Analyst", "Data Engineer"],
    "Jr. Designer":               ["UI/UX Designer", "Visual Designer"],
        "Software Engineer":          ["Senior Software Engineer", "Backend Developer", "Full Stack Developer"],
    "Senior Software Engineer":   ["Tech Lead", "Solutions Architect"],
    "Backend Developer":          ["Senior Backend Developer", "DevOps Engineer"],
    "Senior Backend Developer":   ["Tech Lead", "Solutions Architect"],
    "Frontend Developer":         ["Senior Frontend Developer", "Full Stack Developer"],
    "Senior Frontend Developer":  ["Tech Lead", "Design Lead"],
    "Full Stack Developer":       ["Senior Full Stack Developer"],
    "Senior Full Stack Developer":["Tech Lead", "Solutions Architect"],
    "Mobile Developer (Android)": ["Senior Software Engineer", "Tech Lead"],
    "Mobile Developer (iOS)":     ["Senior Software Engineer", "Tech Lead"],
    "React Native Developer":     ["Senior Frontend Developer", "Full Stack Developer"],
    "Flutter Developer":          ["Senior Frontend Developer", "Mobile Developer (Android)"],
    "Game Developer":             ["Senior Software Engineer", "AR/VR Developer"],
    "AR/VR Developer":            ["Senior Software Engineer", "Tech Lead"],
    "Embedded Systems Engineer":  ["Senior Software Engineer", "Solutions Architect"],
    "Robotics Engineer":          ["ML Engineer", "Senior Software Engineer"],
    "Blockchain Developer":       ["Smart Contract Developer", "Senior Software Engineer"],
    "Smart Contract Developer":   ["Web3 Developer", "Blockchain Architect"],
    "Web3 Developer":             ["Blockchain Architect", "Tech Lead"],
    "Blockchain Architect":       ["Solutions Architect", "CTO"],
    "Prompt Engineer":            ["AI Engineer", "ML Engineer"],

    # ── DevOps / Cloud / SRE ───────────────────────────────────
    "Cloud Engineer":             ["Senior DevOps Engineer", "Platform Engineer"],
    "DevOps Engineer":            ["Senior DevOps Engineer", "Platform Engineer"],
    "Senior DevOps Engineer":     ["Site Reliability Engineer", "Cloud Architect"],
    "Site Reliability Engineer":  ["Cloud Architect", "Engineering Manager"],
    "Platform Engineer":          ["Cloud Architect", "Solutions Architect"],
    "MLOps Engineer":             ["Senior ML Engineer", "Cloud Architect"],
    "Infrastructure Engineer":    ["DevOps Engineer", "Cloud Engineer"],
    "Cloud Architect":            ["Solutions Architect", "CTO", "VP Engineering"],
    "Solutions Architect":        ["CTO", "VP Engineering"],

    # ── Data / Analytics ───────────────────────────────────────
    "Data Analyst":               ["Senior Data Analyst", "Business Analyst", "Analytics Engineer"],
    "Senior Data Analyst":        ["Data Scientist", "Business Intelligence Analyst", "Data Strategist", "Product Manager"],
    "Business Intelligence Analyst": ["Senior Data Analyst", "Data Scientist"],
    "Analytics Engineer":         ["Senior Data Analyst", "Data Engineer"],
    "Business Analyst":           ["Senior Data Analyst", "Product Manager"],
    "Database Administrator":     ["Data Engineer", "Solutions Architect"],
    "Data Engineer":              ["Senior Data Engineer", "Data Scientist"],
    "Senior Data Engineer":       ["Cloud Architect", "Data Strategist"],
    "Data Scientist":             ["Senior Data Scientist", "ML Engineer", "ML Researcher"],
    "Senior Data Scientist":      ["ML Researcher", "Data Strategist", "Engineering Manager"],
    "Decision Scientist":         ["Senior Data Scientist", "Data Strategist"],
    "Data Strategist":            ["VP Product", "Director of Engineering", "CTO"],
    "Quantitative Researcher":    ["ML Researcher", "Algorithmic Trader"],
    "AI Ethics Researcher":       ["ML Researcher", "AI Safety Researcher"],
    "AI Safety Researcher":       ["ML Researcher", "CTO"],

    # ── ML / AI ────────────────────────────────────────────────
    "ML Engineer":                ["Senior ML Engineer", "AI Engineer", "NLP Engineer"],
    "Senior ML Engineer":         ["AI Engineer", "ML Researcher", "Tech Lead"],
    "NLP Engineer":               ["Senior ML Engineer", "ML Researcher"],
    "Computer Vision Engineer":   ["Senior ML Engineer", "ML Researcher"],
    "ML Researcher":              ["Senior AI Engineer", "AI Safety Researcher"],
    "AI Engineer":                ["Senior AI Engineer", "Tech Lead"],
    "Senior AI Engineer":         ["Engineering Manager", "CTO"],

    # ── Management ─────────────────────────────────────────────
    "Tech Lead":                  ["Engineering Manager", "Solutions Architect"],
    "Scrum Master":               ["Agile Coach", "Engineering Manager"],
    "Agile Coach":                ["Director of Engineering", "VP Engineering"],
    "Engineering Manager":        ["Director of Engineering", "VP Engineering"],
    "Director of Engineering":    ["VP Engineering", "CTO"],
    "VP Engineering":             ["CTO", "CEO"],
    "Product Manager":            ["Senior Product Manager", "Technical Product Manager"],
    "Technical Product Manager":  ["Senior Product Manager", "Engineering Manager"],
    "AI Product Manager":         ["Senior Product Manager", "VP Product"],
    "Senior Product Manager":     ["VP Product", "CPO"],
    "VP Product":                 ["CPO", "CEO"],
    "CPO":                        ["CEO"],
    "CTO":                        ["CEO"],
    "HR Tech Specialist":         ["People Analytics Manager"],
    "People Analytics Manager":   ["Director of Engineering", "VP Product"],

    # ── Design ─────────────────────────────────────────────────
    "Visual Designer":            ["UI/UX Designer", "Motion Designer"],
    "Motion Designer":            ["UI/UX Designer"],
    "Interaction Designer":       ["Senior UI/UX Designer"],
    "UX Researcher":              ["Senior UI/UX Designer", "Product Designer"],
    "UI/UX Designer":             ["Senior UI/UX Designer", "Product Designer"],
    "Senior UI/UX Designer":      ["Design Lead", "Product Designer"],
    "Product Designer":           ["Senior Product Designer", "Product Manager"],
    "Senior Product Designer":    ["Design Lead", "AI Product Manager"],
    "Design Lead":                ["VP Product", "CPO"],

    # ── Security ───────────────────────────────────────────────
    "SOC Analyst":                ["Cybersecurity Analyst"],
    "Cybersecurity Analyst":      ["Senior Cybersecurity Analyst", "Penetration Tester"],
    "Senior Cybersecurity Analyst":["Security Engineer", "Cloud Security Engineer"],
    "Penetration Tester":         ["Security Engineer"],
    "Security Engineer":          ["Security Architect", "Cloud Security Engineer"],
    "Cloud Security Engineer":    ["Security Architect"],
    "Data Privacy Officer":       ["Security Architect", "General Counsel"],
    "Security Architect":         ["CISO"],
    "CISO":                       ["CEO", "CTO"],

    # ── Finance ────────────────────────────────────────────────
    "Investment Analyst":         ["Financial Analyst"],
    "Financial Analyst":          ["Senior Financial Analyst", "Risk Analyst"],
    "Senior Financial Analyst":   ["Quantitative Analyst", "Data Scientist"],
    "Risk Analyst":               ["Senior Financial Analyst", "Quantitative Analyst"],
    "Quantitative Analyst":       ["Quantitative Researcher", "Algorithmic Trader"],
    "Algorithmic Trader":         ["Data Strategist", "CFO"],
    "CFO":                        ["CEO"],

    # ── Healthcare ─────────────────────────────────────────────
    "Health Informatics Specialist": ["Health Data Analyst"],
    "Health Data Analyst":        ["Clinical Data Scientist", "Data Scientist"],
    "Biomedical Engineer":        ["Clinical Data Scientist", "ML Engineer"],
    "Clinical Data Scientist":    ["Clinical AI Researcher", "ML Researcher"],
    "Clinical AI Researcher":     ["AI Safety Researcher", "ML Researcher"],
    "Digital Health Product Manager": ["Senior Product Manager", "VP Product"],

    # ── Legal ──────────────────────────────────────────────────
    "Compliance Analyst":         ["Legal Analyst"],
    "Legal Analyst":              ["Legal Tech Specialist", "Legal Operations Manager", "Business Analyst"],
    "Legal Tech Specialist":      ["Legal Operations Manager", "Product Manager"],
    "Legal Operations Manager":   ["General Counsel", "Director of Engineering"],
    "General Counsel":            ["CEO", "CPO"],

    # ── Education ──────────────────────────────────────────────
    "Instructional Designer":     ["EdTech Specialist"],
    "EdTech Specialist":          ["EdTech Product Manager", "Learning & Development Manager"],
    "Learning & Development Manager": ["People Analytics Manager", "Director of Engineering"],
    "EdTech Product Manager":     ["Senior Product Manager", "VP Product"],

    # ── Marketing ──────────────────────────────────────────────
    "SEO Specialist":             ["Growth Marketer", "Content Strategist"],
    "Content Strategist":         ["Growth Marketer", "Marketing Analyst"],
    "Marketing Analyst":          ["Senior Data Analyst", "Growth Marketer"],
    "Performance Marketer":       ["Growth Marketer"],
    "Growth Marketer":            ["Senior Product Manager", "CMO"],
    # ── Terminal Executive Nodes ───────────────────────────────
    # These must exist as keys so BFS node_map includes them.
    "CMO":            ["CEO"],
    "CEO":            [],
}


def find_career_path(start: str, goal: str) -> list[str]:
    """
    BFS shortest path between any two roles in CAREER_GRAPH.
    Case-insensitive node resolution.
    Returns [] if no path is found.
    """
    node_map = {n.lower(): n for n in CAREER_GRAPH}
    start_key = start.strip().lower()
    goal_key  = goal.strip().lower()

    if start_key not in node_map or goal_key not in node_map:
        return []

    canonical_start = node_map[start_key]
    canonical_goal  = node_map[goal_key]

    if canonical_start == canonical_goal:
        return [canonical_start]

    queue:   deque[list[str]] = deque([[canonical_start]])
    visited: set[str]         = set()

    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == canonical_goal:
            return path
        if node not in visited:
            visited.add(node)
            for neighbor in CAREER_GRAPH.get(node, []):
                queue.append(path + [neighbor])
    return []


def list_career_graph_nodes() -> list[str]:
    """Return all known career roles — useful for UI autocomplete."""
    return sorted(CAREER_GRAPH.keys())


def get_job_count() -> int:
    """Returns total number of roles in the loaded JOB_DB."""
    return len(JOB_DB)


def get_graph_node_count() -> int:
    """Returns total number of nodes in CAREER_GRAPH."""
    return len(CAREER_GRAPH)


# ============================================================
# MODULE 7 — CAREER AGENT  (phase-based)
# ============================================================

ROLE_ROADMAPS: dict[str, list[str]] = {
    "ML Engineer":             ["Learn Python fundamentals",
                                "Study Statistics & Linear Algebra",
                                "Master scikit-learn and Pandas",
                                "Deep-dive into Deep Learning (PyTorch / TensorFlow)",
                                "Build and deploy end-to-end ML projects",
                                "Learn MLOps (Docker, CI/CD, monitoring)"],
    "Senior ML Engineer":      ["Lead ML projects end-to-end",
                                "Mentor junior engineers",
                                "Own model evaluation and deployment pipelines",
                                "Contribute to architecture decisions"],
    "AI Engineer":             ["Strong Python & software engineering",
                                "Understand LLMs & Transformers",
                                "Learn LangChain / LlamaIndex",
                                "Build RAG pipelines",
                                "Deploy models with FastAPI + Docker",
                                "Cloud deployment (AWS/GCP)"],
    "Senior AI Engineer":      ["Architect production-grade AI systems",
                                "Lead cross-functional AI projects",
                                "Design evaluation frameworks for LLMs",
                                "Mentor and grow the AI team"],
    "MLOps Engineer":          ["Master Docker and Kubernetes",
                                "Learn ML experiment tracking (MLflow/W&B)",
                                "Build CI/CD pipelines for model deployment",
                                "Set up monitoring for model drift",
                                "Learn cloud ML platforms (SageMaker/Vertex AI)"],
    "NLP Engineer":            ["Learn Python and ML fundamentals",
                                "Study transformer architecture (BERT, GPT)",
                                "Master Hugging Face ecosystem",
                                "Build text classification and NER pipelines",
                                "Learn fine-tuning and prompt engineering"],
    "Computer Vision Engineer":["Learn Python and ML fundamentals",
                                "Study CNN architectures (ResNet, YOLO, etc.)",
                                "Master OpenCV and torchvision",
                                "Build image classification and detection projects",
                                "Learn deployment (ONNX, TensorRT)"],
    "Data Scientist":          ["Learn Python (Pandas, NumPy, Matplotlib)",
                                "Master Statistics & Probability",
                                "Study Machine Learning (supervised + unsupervised)",
                                "Practice on real-world datasets (Kaggle)",
                                "Learn SQL for data extraction",
                                "Build a portfolio with storytelling dashboards"],
    "Senior Data Scientist":   ["Lead end-to-end data science projects",
                                "Define experimentation frameworks (A/B testing)",
                                "Translate business problems into ML solutions",
                                "Mentor junior data scientists"],
    "Data Analyst":            ["Learn SQL deeply (JOINs, window functions)",
                                "Master Excel / Google Sheets",
                                "Learn Power BI or Tableau",
                                "Understand Statistics basics",
                                "Learn Python (Pandas, Matplotlib)"],
    "Senior Data Analyst":     ["Own end-to-end analytics projects",
                                "Build self-serve dashboards for stakeholders",
                                "Define KPIs and metrics frameworks",
                                "Mentor junior analysts"],
    "Data Engineer":           ["Learn Python and SQL deeply",
                                "Master Apache Spark and Kafka",
                                "Study data warehouse design (star schema, etc.)",
                                "Learn cloud data platforms (BigQuery, Redshift, Snowflake)",
                                "Build and schedule ETL pipelines (Airflow)"],
    "Analytics Engineer":      ["Learn SQL and dbt deeply",
                                "Understand data modelling principles",
                                "Master a BI tool (Looker, Tableau)",
                                "Learn Python for data transformation"],
    "Software Engineer":       ["Learn core CS (data structures, algorithms)",
                                "Master at least one language (Python / Java / JavaScript)",
                                "Learn Git & collaborative development",
                                "Build full projects (APIs, services)",
                                "Contribute to open source"],
    "Senior Software Engineer":["Lead design of complex systems",
                                "Conduct code reviews and mentor juniors",
                                "Define engineering best practices",
                                "Contribute to architecture decisions"],
    "Full Stack Developer":    ["Learn HTML, CSS, JavaScript",
                                "Master a frontend framework (React / Vue)",
                                "Learn backend (Node.js or Django / FastAPI)",
                                "Understand databases (SQL + NoSQL)",
                                "Learn Docker and basic deployment"],
    "DevOps Engineer":         ["Learn Linux & shell scripting",
                                "Master Docker & Kubernetes",
                                "Learn CI/CD pipelines (GitHub Actions / Jenkins)",
                                "Study cloud platforms (AWS / GCP / Azure)",
                                "Learn IaC (Terraform)"],
    "Senior DevOps Engineer":  ["Architect multi-region cloud infrastructure",
                                "Lead incident response and post-mortems",
                                "Define SLO/SLA frameworks",
                                "Mentor junior DevOps engineers"],
    "Site Reliability Engineer":["Learn SLO/SLA/SLI concepts",
                                 "Master distributed systems debugging",
                                 "Build observability stacks (Prometheus, Grafana)",
                                 "Automate toil reduction with Python/Go"],
    "Cloud Architect":         ["Master AWS / GCP / Azure deeply",
                                "Learn infrastructure as code (Terraform)",
                                "Understand networking (VPC, subnets, security groups)",
                                "Study cost optimisation strategies",
                                "Earn cloud certifications (AWS SAA, GCP ACE)"],
    "Product Manager":         ["Understand user research techniques",
                                "Learn Agile / Scrum methodologies",
                                "Study product metrics (retention, funnel analysis)",
                                "Develop stakeholder communication skills",
                                "Learn basic SQL for data queries",
                                "Build product strategy and roadmap skills"],
    "Senior Product Manager":  ["Own a product line end-to-end",
                                "Define go-to-market strategy",
                                "Lead cross-functional teams",
                                "Coach junior PMs"],
    "AI Product Manager":      ["Understand AI/ML concepts (non-coding)",
                                "Learn LLM capabilities and limitations",
                                "Master product roadmap for AI features",
                                "Study AI ethics and responsible AI",
                                "Develop skills in A/B testing for AI features"],
    "Technical Product Manager":["Learn SQL and data analysis",
                                  "Understand system design basics",
                                  "Master API documentation reading",
                                  "Bridge technical and business requirements"],
    "Engineering Manager":     ["Develop leadership & mentoring skills",
                                "Learn conflict resolution",
                                "Master Agile project management",
                                "Study engineering metrics (DORA, cycle time)",
                                "Build cross-functional communication skills"],
    "Cybersecurity Analyst":   ["Learn Networking fundamentals (TCP/IP, DNS)",
                                "Study operating systems (Linux, Windows)",
                                "Learn ethical hacking & penetration testing",
                                "Study SIEM tools",
                                "Earn certifications (CompTIA Security+, CEH)"],
    "Security Engineer":       ["Master network and application security",
                                "Learn cloud security architecture",
                                "Practice threat modelling",
                                "Earn advanced certs (CISSP, OSCP)"],
    "UI/UX Designer":          ["Learn design principles (typography, colour, layout)",
                                "Master Figma (components, auto-layout, prototypes)",
                                "Study UX research methods (interviews, usability tests)",
                                "Build a strong portfolio (3–5 case studies)",
                                "Learn basic HTML/CSS for developer collaboration"],
    "Product Designer":        ["Own the full design process (research → delivery)",
                                "Lead design sprints",
                                "Define and maintain a design system",
                                "Collaborate closely with PM and engineering"],
    "Financial Analyst":       ["Master Excel financial modelling",
                                "Learn SQL for data extraction",
                                "Study valuation techniques (DCF, comparables)",
                                "Earn CFA Level 1"],
    "Quantitative Analyst":    ["Master Python for quantitative finance",
                                "Study stochastic calculus and derivatives pricing",
                                "Learn backtesting frameworks",
                                "Earn FRM or CFA"],
    "Blockchain Developer":    ["Learn Solidity and smart contract patterns",
                                "Understand consensus mechanisms (PoW, PoS)",
                                "Build DApps on Ethereum / Solana",
                                "Study DeFi protocols and Web3 ecosystem"],
    "Game Developer":          ["Master a game engine (Unity / Unreal)",
                                "Learn C++ / C# for game programming",
                                "Study graphics programming (shaders, rendering)",
                                "Build and ship a small game to your portfolio"],
    "Prompt Engineer":         ["Understand LLM architecture and limitations",
                                "Learn structured prompting techniques (chain-of-thought, few-shot)",
                                "Study LangChain and agent frameworks",
                                "Build AI-powered tools and applications",
                                "Document and evaluate prompt quality systematically"],
    "Health Data Analyst":     ["Learn healthcare data standards (HL7, FHIR)",
                                "Master SQL and Python for clinical datasets",
                                "Study biostatistics",
                                "Build familiarity with EHR systems"],
    "Clinical Data Scientist": ["Learn clinical trial methodology",
                                "Master survival analysis and mixed-effects models",
                                "Study FDA/EMA regulatory requirements",
                                "Build ML models on medical imaging or EHR data"],
    "Legal Analyst":           ["Understand contract law fundamentals",
                                "Learn legal research tools (LexisNexis, Westlaw)",
                                "Study compliance frameworks (GDPR, HIPAA)",
                                "Learn data analysis for legal discovery"],
    "Growth Marketer":         ["Master acquisition channel analytics",
                                "Learn A/B testing frameworks",
                                "Study customer lifetime value and retention metrics",
                                "Build SQL skills for funnel analysis"],
}

SKILL_PREREQUISITES: dict[str, list[str]] = {
    "Machine Learning":   ["Python", "Statistics"],
    "Deep Learning":      ["Python", "Machine Learning"],
    "NLP":                ["Python", "Machine Learning", "Deep Learning"],
    "LangChain":          ["Python", "Deep Learning", "GenAI"],
    "GenAI":              ["Python", "Machine Learning"],
    "Kubernetes":         ["Docker", "Linux"],
    "Terraform":          ["Cloud (AWS/GCP)", "Linux"],
    "Spark":              ["Python", "SQL"],
    "Blockchain":         ["Python", "JavaScript"],
    "React":              ["JavaScript"],
    "Node.js":            ["JavaScript"],
    "FastAPI":            ["Python"],
    "Django":             ["Python"],
    "Cloud (AWS/GCP)":    ["Linux", "Networking"],
    "Solidity":           ["Blockchain", "JavaScript"],
}


def career_agent(skills: list[str], goal: str) -> dict:
    """
    Phase-based career agent.

    Phases:
      Beginner     — > 5 required skills missing
      Intermediate — 3–5 required skills missing
      Advanced     — ≤ 2 required skills missing

    Returns: goal, phase, roadmap, recommended_actions, skill_prerequisites
    """
    goal_key = next(
        (k for k in ROLE_ROADMAPS if k.lower() == goal.strip().lower()),
        None
    )
    roadmap = ROLE_ROADMAPS.get(goal_key, []) if goal_key else [
        "Build strong fundamentals in your domain",
        "Create portfolio projects relevant to the role",
        "Network with professionals already in that role",
        "Apply to entry-level positions to gain experience",
    ]

    target_skills: list[str] = []
    if goal_key:
        for title, meta in JOB_DB.items():
            if title.lower() == goal_key.lower():
                target_skills = meta["skills"]
                break

    missing = [s for s in target_skills if s not in skills]

    # Decision Tree phase classification (CD: Module 4 — Decision Trees)
    matched_count  = len(target_skills) - len(missing)
    total_required = max(len(target_skills), 1)
    match_pct      = (matched_count / total_required) * 100
    user_skill_count = len(skills)
    phase = str(_PHASE_CLF.predict(
        [[matched_count, len(missing), total_required, user_skill_count, match_pct]]
    )[0])

    recommended_actions = (
        [f"Learn {s}" for s in missing]
        if missing
        else ["Deepen expertise and build portfolio projects"]
    )

    prereq_needed: list[str] = []
    for skill in missing:
        for prereq in SKILL_PREREQUISITES.get(skill, []):
            if prereq not in skills and prereq not in prereq_needed:
                prereq_needed.append(f"Learn {prereq} before {skill}")

    return {
        "goal":                goal,
        "phase":               phase,
        "roadmap":             roadmap,
        "recommended_actions": recommended_actions,
        "skill_prerequisites": prereq_needed,
    }


# ============================================================
# MODULE 8 — SEARCH VISUALIZER
# Career graph used by the front-end canvas.
# All six algorithms run purely in Python and return a
# step-by-step trace that app.py serialises to JSON.
#
# Algorithms:
#   BFS          — Breadth-First Search (FIFO queue)
#   DFS          — Depth-First Search   (LIFO stack)
#   A*           — Heuristic best-first (f = g + h)
#   AO*          — AND-OR graph search  (simplified OR graph)
#   Minimax      — Game-tree search     (MAX/MIN alternation)
#   Alpha-Beta   — Minimax + α-β pruning
# ============================================================

# ── Visualizer graph ──────────────────────────────────────
# 12 nodes matching the HTML canvas exactly.
# Each node: id, label, heuristic-to-goal (h).
SV_GRAPH_NODES: list[dict] = [
    {"id": 0,  "label": "Junior Dev",     "h": 6},
    {"id": 1,  "label": "Jr. Data Eng.",  "h": 6},
    {"id": 2,  "label": "Jr. Designer",   "h": 7},
    {"id": 3,  "label": "Data Analyst",   "h": 5},
    {"id": 4,  "label": "SW. Engineer",   "h": 4},
    {"id": 5,  "label": "UX Lead",        "h": 5},
    {"id": 6,  "label": "Sr. Engineer",   "h": 2},
    {"id": 7,  "label": "Data Scientist", "h": 3},
    {"id": 8,  "label": "Product Mgr",    "h": 4},
    {"id": 9,  "label": "ML Engineer",    "h": 1},
    {"id": 10, "label": "Eng Manager",    "h": 1},
    {"id": 11, "label": "CTO",            "h": 0},
]

# Undirected edges — same as HTML side
SV_GRAPH_EDGES: list[tuple[int, int]] = [
    (0, 4), (0, 1), (1, 3), (1, 7), (2, 5), (2, 3),
    (3, 7), (3, 8), (4, 6), (4, 7), (5, 8),
    (6, 10), (6, 9), (7, 9), (7, 8), (8, 10),
    (9, 11), (10, 11),
]

# Build adjacency list once at import time
_SV_ADJ: dict[int, list[int]] = {n["id"]: [] for n in SV_GRAPH_NODES}
for _a, _b in SV_GRAPH_EDGES:
    _SV_ADJ[_a].append(_b)
    _SV_ADJ[_b].append(_a)


def _sv_node_label(node_id: int) -> str:
    return SV_GRAPH_NODES[node_id]["label"]


def _sv_h(node_id: int) -> int:
    """Heuristic value for node."""
    return SV_GRAPH_NODES[node_id]["h"]


def _sv_reconstruct_path(parent: dict[int, int | None], goal: int) -> list[int]:
    """Walk parent pointers back to root."""
    path: list[int] = []
    cur: int | None = goal
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    return list(reversed(path))


# ── Step dataclass ────────────────────────────────────────

@dataclass
class SvStep:
    """One atomic step returned to the front-end."""
    step_num:    int
    action:      str          # 'visit' | 'queue' | 'prune' | 'found' | 'done'
    node_id:     int
    node_label:  str
    detail:      str          # human-readable log line
    visited:     list[int]
    queued:      list[int]
    pruned:      list[int]
    path:        list[int]    # populated on 'found'
    depth:       int
    extra:       dict         # algo-specific (g, f, role, alpha, beta …)


@dataclass
class SvResult:
    """Full trace returned by a run_sv_* function."""
    algo:        str
    start:       int
    goal:        int
    steps:       list[SvStep]
    path:        list[int]
    found:       bool
    node_labels: list[str]   # label index for convenience


# ── BFS ───────────────────────────────────────────────────

def run_sv_bfs(start: int, goal: int) -> SvResult:
    """Breadth-First Search — guarantees shortest path."""
    from collections import deque as _deque

    visited:  set[int]         = set()
    queued:   set[int]         = {start}
    parent:   dict[int, int | None] = {start: None}
    queue:    _deque           = _deque([(start, 0)])   # (node, depth)
    steps:    list[SvStep]     = []
    pruned:   list[int]        = []
    step_n                     = 0
    found_path: list[int]      = []

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=list(pruned),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while queue:
        node, depth = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        _snap("visit", node,
              f"Visited: {_sv_node_label(node)} (depth {depth})", depth)

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  depth, {"path": found_path})
            return SvResult("bfs", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        for nb in _SV_ADJ[node]:
            if nb not in visited and nb not in queued:
                queue.append((nb, depth + 1))
                queued.add(nb)
                parent[nb] = node
                _snap("queue", nb,
                      f"  Queued: {_sv_node_label(nb)}", depth + 1)

    _snap("done", start, "No path found — queue exhausted.", 0)
    return SvResult("bfs", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── DFS ───────────────────────────────────────────────────

def run_sv_dfs(start: int, goal: int) -> SvResult:
    """Depth-First Search — uses an explicit stack."""
    visited:  set[int]              = set()
    queued:   set[int]              = {start}
    parent:   dict[int, int | None] = {start: None}
    stack:    list[tuple[int, int]] = [(start, 0)]
    steps:    list[SvStep]          = []
    pruned:   list[int]             = []
    step_n                          = 0
    found_path: list[int]           = []

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=list(pruned),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while stack:
        node, depth = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        _snap("visit", node,
              f"Visited: {_sv_node_label(node)} (depth {depth})", depth)

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  depth, {"path": found_path})
            return SvResult("dfs", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        for nb in reversed(_SV_ADJ[node]):   # reversed so left neighbour goes first
            if nb not in visited:
                stack.append((nb, depth + 1))
                queued.add(nb)
                if nb not in parent:
                    parent[nb] = node
                _snap("queue", nb,
                      f"  Stacked: {_sv_node_label(nb)}", depth + 1)

    _snap("done", start, "No path found — stack exhausted.", 0)
    return SvResult("dfs", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── A* ────────────────────────────────────────────────────

def run_sv_astar(start: int, goal: int) -> SvResult:
    """A* — best-first with f = g + h."""
    import heapq

    visited:  set[int]              = set()
    queued:   set[int]              = {start}
    parent:   dict[int, int | None] = {start: None}
    g_score:  dict[int, int]        = {start: 0}
    # heap: (f, g, node)
    heap = [(0 + _sv_h(start), 0, start)]
    steps:  list[SvStep]            = []
    pruned: list[int]               = []
    step_n                          = 0
    found_path: list[int]           = []

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=list(pruned),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while heap:
        f, g, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        h = _sv_h(node)
        _snap("visit", node,
              f"Visited: {_sv_node_label(node)} | g={g} h={h} f={f}", g,
              {"g": g, "h": h, "f": f})

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  g, {"path": found_path})
            return SvResult("astar", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        for nb in _SV_ADJ[node]:
            if nb in visited:
                continue
            new_g = g + 1
            if new_g < g_score.get(nb, float("inf")):
                g_score[nb] = new_g
                parent[nb]  = node
                new_f = new_g + _sv_h(nb)
                heapq.heappush(heap, (new_f, new_g, nb))
                queued.add(nb)
                _snap("queue", nb,
                      f"  Queued: {_sv_node_label(nb)} (g={new_g} h={_sv_h(nb)} f={new_f})",
                      new_g, {"g": new_g, "h": _sv_h(nb), "f": new_f})

    _snap("done", start, "No path found — open list exhausted.", 0)
    return SvResult("astar", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── AO* ───────────────────────────────────────────────────

def run_sv_aostar(start: int, goal: int) -> SvResult:
    """
    AO* on a simplified AND-OR graph.
    All nodes treated as OR nodes; neighbours are OR-alternatives.
    Picks the best (lowest-h) unvisited neighbour each step.
    """
    from collections import deque as _deque

    visited:  set[int]              = set()
    queued:   set[int]              = {start}
    parent:   dict[int, int | None] = {start: None}
    queue:    _deque                = _deque([(start, 0)])
    steps:    list[SvStep]          = []
    pruned:   list[int]             = []
    step_n                          = 0
    found_path: list[int]           = []

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=list(pruned),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while queue:
        node, depth = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        _snap("visit", node,
              f"AO* Solving OR-node: {_sv_node_label(node)} (depth {depth})", depth)

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  depth, {"path": found_path})
            return SvResult("aostar", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        # Sort unvisited neighbours by heuristic (best first)
        unvisited = [nb for nb in _SV_ADJ[node] if nb not in visited]
        unvisited.sort(key=lambda nb: _sv_h(nb))

        for i, nb in enumerate(unvisited):
            if nb not in queued:
                queue.appendleft((nb, depth + 1))   # depth-priority for best child
                queued.add(nb)
                parent[nb] = node
                label = "Best OR-child" if i == 0 else "Alt subgoal"
                _snap("queue", nb,
                      f"  {label}: {_sv_node_label(nb)} (h={_sv_h(nb)})", depth + 1,
                      {"h": _sv_h(nb), "subgoal_rank": i})

    _snap("done", start, "No path found — queue exhausted.", 0)
    return SvResult("aostar", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── Minimax ───────────────────────────────────────────────

def run_sv_minimax(start: int, goal: int) -> SvResult:
    """
    Minimax — alternates MAX / MIN levels.
    Score heuristic: goal node = 100, others = 100 - h*12.
    """
    from collections import deque as _deque

    visited:  set[int]  = set()
    queued:   set[int]  = {start}
    parent:   dict[int, int | None] = {start: None}
    # queue entries: (node, depth, is_max)
    queue:    _deque    = _deque([(start, 0, True)])
    steps:    list[SvStep] = []
    pruned:   list[int] = []
    step_n              = 0
    found_path: list[int] = []

    def _score(nid: int) -> int:
        return 100 if nid == goal else max(0, 100 - _sv_h(nid) * 12)

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=list(pruned),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while queue:
        node, depth, is_max = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        role  = "MAX" if is_max else "MIN"
        score = _score(node)
        _snap("visit", node,
              f"[{role}] {_sv_node_label(node)} → score {score}", depth,
              {"role": role, "score": score})

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  depth, {"path": found_path})
            return SvResult("minimax", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        for nb in _SV_ADJ[node]:
            if nb not in visited and nb not in queued:
                queue.append((nb, depth + 1, not is_max))
                queued.add(nb)
                parent[nb] = node
                _snap("queue", nb,
                      f"  Queued: {_sv_node_label(nb)} ({'MIN' if is_max else 'MAX'} level)",
                      depth + 1, {"role": "MIN" if is_max else "MAX"})

    _snap("done", start, "No path found — queue exhausted.", 0)
    return SvResult("minimax", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── Alpha-Beta Pruning ────────────────────────────────────

def run_sv_alphabeta(start: int, goal: int) -> SvResult:
    """
    Alpha-Beta Pruning — Minimax with α/β cutoffs.
    Branches that cannot influence the result are pruned.
    """
    from collections import deque as _deque

    visited:  set[int]  = set()
    queued:   set[int]  = {start}
    pruned_set: set[int]= set()
    parent:   dict[int, int | None] = {start: None}
    # queue entries: (node, depth, is_max, alpha, beta)
    queue:    _deque    = _deque([(start, 0, True, -999, 999)])
    steps:    list[SvStep] = []
    step_n              = 0
    found_path: list[int] = []

    def _score(nid: int) -> int:
        return 100 if nid == goal else max(0, 100 - _sv_h(nid) * 12)

    def _snap(action, nid, detail, depth, extra=None):
        nonlocal step_n
        step_n += 1
        steps.append(SvStep(
            step_num=step_n, action=action,
            node_id=nid, node_label=_sv_node_label(nid),
            detail=detail,
            visited=sorted(visited), queued=sorted(queued),
            pruned=sorted(pruned_set),
            path=list(found_path),
            depth=depth, extra=extra or {},
        ))

    while queue:
        node, depth, is_max, alpha, beta = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        queued.discard(node)
        role  = "MAX" if is_max else "MIN"
        score = _score(node)
        _snap("visit", node,
              f"[{role}] {_sv_node_label(node)} α={alpha} β={beta} → score {score}",
              depth, {"role": role, "score": score, "alpha": alpha, "beta": beta})

        if node == goal:
            found_path = _sv_reconstruct_path(parent, goal)
            _snap("found", node,
                  f"Goal reached! Path: {' → '.join(_sv_node_label(i) for i in found_path)}",
                  depth, {"path": found_path})
            return SvResult("alphabeta", start, goal, steps, found_path, True,
                            [n["label"] for n in SV_GRAPH_NODES])

        neighbours = [nb for nb in _SV_ADJ[node]
                      if nb not in visited and nb not in queued]

        # Alpha-Beta pruning: simulate child scores tightening the window.
        # We prune siblings once the window [alpha, beta] collapses.
        cur_alpha, cur_beta = alpha, beta
        prune_remaining = False

        for i, nb in enumerate(neighbours):
            if prune_remaining:
                pruned_set.add(nb)
                _snap("prune", nb,
                      f"  ✂ Pruned: {_sv_node_label(nb)} (alpha-beta cutoff alpha={cur_alpha} beta={cur_beta})",
                      depth + 1,
                      {"alpha": cur_alpha, "beta": cur_beta})
                continue

            nb_score = _score(nb)
            # Simulate child value propagating up to tighten the window
            if is_max:
                cur_alpha = max(cur_alpha, nb_score)
            else:
                cur_beta = min(cur_beta, nb_score)

            # Trigger cutoff: prune the rest of the siblings
            if cur_alpha >= cur_beta and i < len(neighbours) - 1:
                prune_remaining = True

            queue.append((nb, depth + 1, not is_max, cur_alpha, cur_beta))
            queued.add(nb)
            parent[nb] = node
            _snap("queue", nb,
                  f"  Queued: {_sv_node_label(nb)} (alpha={cur_alpha} beta={cur_beta})",
                  depth + 1,
                  {"alpha": cur_alpha, "beta": cur_beta, "role": "MIN" if is_max else "MAX"})


    _snap("done", start, "No path found — queue exhausted.", 0)
    return SvResult("alphabeta", start, goal, steps, [], False,
                    [n["label"] for n in SV_GRAPH_NODES])


# ── Dispatcher ────────────────────────────────────────────

_SV_RUNNERS = {
    "bfs":       run_sv_bfs,
    "dfs":       run_sv_dfs,
    "astar":     run_sv_astar,
    "aostar":    run_sv_aostar,
    "minimax":   run_sv_minimax,
    "alphabeta": run_sv_alphabeta,
}


def run_search_visualizer(algo: str, start: int, goal: int) -> dict:
    """
    Public entry point called by app.py.

    Parameters
    ----------
    algo  : one of 'bfs' | 'dfs' | 'astar' | 'aostar' | 'minimax' | 'alphabeta'
    start : integer node id (0–11)
    goal  : integer node id (0–11)

    Returns
    -------
    JSON-serialisable dict with keys:
        algo, start, goal, found, path, path_labels,
        steps  → list of step dicts (matches SvStep fields),
        nodes  → list of {id, label, h} for the front-end
    """
    algo = algo.strip().lower()
    if algo not in _SV_RUNNERS:
        return {"error": f"Unknown algorithm '{algo}'. Choose from: {list(_SV_RUNNERS)}"}

    n_nodes = len(SV_GRAPH_NODES)
    if not (0 <= start < n_nodes and 0 <= goal < n_nodes):
        return {"error": f"Node ids must be 0–{n_nodes - 1}. Got start={start}, goal={goal}"}

    result: SvResult = _SV_RUNNERS[algo](start, goal)

    return {
        "algo":        result.algo,
        "start":       result.start,
        "goal":        result.goal,
        "found":       result.found,
        "path":        result.path,
        "path_labels": [_sv_node_label(i) for i in result.path],
        "nodes": [
            {"id": n["id"], "label": n["label"], "h": n["h"]}
            for n in SV_GRAPH_NODES
        ],
        "steps": [
            {
                "step_num":   s.step_num,
                "action":     s.action,
                "node_id":    s.node_id,
                "node_label": s.node_label,
                "detail":     s.detail,
                "visited":    s.visited,
                "queued":     s.queued,
                "pruned":     s.pruned,
                "path":       s.path,
                "depth":      s.depth,
                "extra":      s.extra,
            }
            for s in result.steps
        ],
    }


def get_sv_graph_info() -> dict:
    """
    Returns graph structure for front-end initialisation.
    Called by app.py's /sv-graph endpoint (optional).
    """
    return {
        "nodes": SV_GRAPH_NODES,
        "edges": [{"from": a, "to": b} for a, b in SV_GRAPH_EDGES],
        "algorithms": list(_SV_RUNNERS.keys()),
    }


# ============================================================
# DEMO
# ============================================================

def _demo():
    print("=" * 70)
    print(f"  HIREAI — LOGIC.PY v4 DEMO")
    print(f"  Jobs loaded : {get_job_count()}   |   Graph nodes : {get_graph_node_count()}")
    print("=" * 70)

    skills = ["Python", "Machine Learning", "SQL", "Docker"]

    print("\n[ Module 2 ] Profile Builder")
    profile = build_profile(skills=skills, years_of_experience=3, domain="data")
    for job in profile.recommended_jobs:
        print(f"    {job.title:<35} {job.score:>5.1f}%  ({job.category})  ~{job.avg_salary_lpa} LPA")

    print("\n[ Module 3 ] Skill Gap — 'Designer' (token match)")
    gap = skill_gap_analysis(user_skills=skills, target_role="Designer")
    print(f"    Matched to  : {gap.target_role}")
    print(f"    Match score : {gap.match_score}%  |  Missing: {gap.skills_missing}")

    print("\n[ Module 4 ] Job Quality — 6-tier")
    for sal, g, wl, loc, label in [(3,1,1,1,"bad"), (9,4,3,2,"good"), (25,5,5,5,"outstanding")]:
        q = evaluate_job_quality(sal, g, wl, loc)
        print(f"    [{label}]  →  {q.verdict} ({q.overall_pct}%)")

    print("\n[ Module 6 ] Career Paths (80+ node graph)")
    paths = [
        ("SOC Analyst",     "CISO"),
        ("Data Analyst",    "CEO"),
        ("UI/UX Designer",  "CPO"),
        ("SEO Specialist",  "CMO"),
        ("Legal Analyst",   "CEO"),
        ("Health Data Analyst", "CTO"),
    ]
    for src, dst in paths:
        path = find_career_path(src, dst)
        print(f"    {src} → {dst}")
        print(f"        {' → '.join(path) if path else 'No path found'}")

    print("\n[ Module 7 ] Career Agent — goal: AI Engineer")
    result = career_agent(skills, "AI Engineer")
    print(f"    Phase   : {result['phase']}")
    print(f"    Actions : {result['recommended_actions']}")
    print(f"    Prereqs : {result['skill_prerequisites']}")
    print("=" * 70)


if __name__ == "__main__":
    _demo()