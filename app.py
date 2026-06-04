from logic import (
    find_career_path, career_agent, skill_gap_analysis,
    detect_skills_from_text, ALL_SKILLS, JOB_DB, JOB_REQUIREMENTS,
    DOMAIN_SKILL_MAP, CAREER_GRAPH, list_career_graph_nodes,
    evaluate_job_quality,                          # Module 4 — 6-tier evaluator
    run_search_visualizer, get_sv_graph_info,      # Module 8 — Search Visualizer
    predict_career_growth,                         # Module 5 — used by /career-growth
    predict_career_readiness,                      # Module 5 — Logistic Regression readiness
    build_profile as logic_build_profile,          # Module 2 — Profile Builder
    INTERVIEW_QUESTION_BANK,                       # Single source of truth for interview Qs
    detect_domain,                                 # Single source of truth for domain classification
)
from flask import Flask, request, jsonify, render_template
import os, re, uuid, json, logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("hireai")

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ════════════════════════════════════════════════════════════
# CNN  —  loaded once at startup
# ════════════════════════════════════════════════════════════

CNN_MODEL    = None
CNN_IMG_SIZE = 224
CNN_CLASS_NAMES = ["non_technical", "technical"]


def load_cnn():
    global CNN_MODEL
    model_path = "resume_model.keras"
    if not os.path.exists(model_path):
        log.info("CNN model not found (%s) — running in keyword-only mode.", model_path)
        return
    try:
        import tensorflow as tf
        CNN_MODEL = tf.keras.models.load_model(model_path)
        log.info("✅  CNN model loaded from %s", model_path)
    except Exception as e:
        log.warning("Could not load CNN model: %s", e)
        CNN_MODEL = None


def cnn_predict(image_path: str) -> dict | None:
    if CNN_MODEL is None:
        return None
    try:
        from tensorflow.keras.applications.efficientnet import preprocess_input
        import numpy as np
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        img = img.resize((CNN_IMG_SIZE, CNN_IMG_SIZE), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)
        arr = preprocess_input(arr)
        arr = np.expand_dims(arr, axis=0)

        probs    = CNN_MODEL.predict(arr, verbose=0)[0]
        top_idx  = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        domain   = CNN_CLASS_NAMES[top_idx]

        top2_idx = np.argsort(probs)[::-1][:2]
        top3 = [
            {
                "label":      CNN_CLASS_NAMES[idx],
                "domain":     CNN_CLASS_NAMES[idx],
                "confidence": round(float(probs[idx]) * 100, 1),
            }
            for idx in top2_idx
        ]

        return {
            "domain":       domain,
            "experience":   "unknown",
            "confidence":   f"{round(top_prob * 100, 1)}%",
            "top3":         top3,
            "model_active": True,
        }
    except Exception as e:
        log.warning("CNN prediction failed: %s", e)
        return None


# ════════════════════════════════════════════════════════════
# Derived data for meta endpoint
# ════════════════════════════════════════════════════════════


# FIX #4 — verdict labels exactly match logic.py's evaluate_job_quality() output.
# Tiers in logic.py: Outstanding ≥90, Excellent ≥75, Good ≥60, Average ≥45, Bad ≥30, Worst <30
QUALITY_VERDICTS = ("Outstanding", "Excellent", "Good", "Average", "Bad", "Worst")

# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def match_jobs(skills: list, top_n: int = 4) -> list:
    """
    Score every job in JOB_DB against user skills.
    Returns [[title, pct], ...] tuples — matching the frontend's expected format.
    """
    results = []
    for title, meta in JOB_DB.items():
        required = meta.get("skills", [])
        if not required:
            continue
        matched = sum(1 for s in required if s in skills)
        pct = round((matched / len(required)) * 100)
        results.append([title, pct])
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n]


def get_questions(skills: list, n: int = 5) -> list:
    # Flatten all questions from INTERVIEW_QUESTION_BANK (logic.py) for detected skills.
    qs: list[str] = []
    for s in skills:
        qs.extend(INTERVIEW_QUESTION_BANK.get(s, []))
    qs += [
        "Where do you see your career in the next 3 years?",
        "Describe a challenging problem you solved and the approach you took.",
        "How do you stay current with trends in your field?",
        "Tell me about a time you received critical feedback and how you responded.",
        "What motivates you most in your day-to-day work?",
    ]
    return list(dict.fromkeys(qs))[:n]


def extract_text_from_image(path: str) -> str:
    try:
        from PIL import Image
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        img = Image.open(path)
        w, h = img.size
        if w < 1000:
            scale = 1000 / w
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        return pytesseract.image_to_string(img, config="--psm 6").strip()
    except ImportError:
        return ""
    except Exception as e:
        log.warning("OCR failed: %s", e)
        return ""

# ════════════════════════════════════════════════════════════
# Routes
# ════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/meta", methods=["GET"])
def meta():
    """
    Returns all dynamic data the frontend needs:
    - all_skills       : full expanded skill list
    - job_keys         : legacy dropdown keys
    - job_labels       : key → label map
    - all_roles        : every role in JOB_DB (for open-text autocomplete)
    - role_skills      : role → required skills map (FIX #2 — was missing, breaks
                         index.html loadMeta() JOB_REQUIREMENTS_MAP population)
    - career_nodes     : all nodes in the career graph
    - domains          : available domain names
    - cnn_active       : whether the CNN model is loaded
    - quality_verdicts : ordered verdict tier labels so frontend COLOR_MAP can
                         stay in sync with logic.py (FIX #4)
    """
    return jsonify({
        "all_skills":       ALL_SKILLS,
        "job_keys":         list(JOB_REQUIREMENTS.keys()),
        "job_labels":       {k: v["label"] for k, v in JOB_REQUIREMENTS.items()},
        "all_roles":        sorted(JOB_DB.keys()),
        # FIX #2 — populate frontend JOB_REQUIREMENTS_MAP for Skill Gap autocomplete
        "role_skills":      {title: meta["skills"] for title, meta in JOB_DB.items()},
        "career_nodes":     list_career_graph_nodes(),
        "domains":          list(DOMAIN_SKILL_MAP.keys()),
        "cnn_active":       CNN_MODEL is not None,
        # FIX #4 — expose verdict labels so frontend COLOR_MAP can be validated
        "quality_verdicts": list(QUALITY_VERDICTS),
    })


@app.route("/analyze", methods=["POST"])
def analyze_resume():
    """
    Module 1 — Resume Analyzer.
    Accepts image files (PNG/JPG/WEBP/BMP).
    Uses dynamic skill detection (keyword + NLP extraction).
    """
    if "resume" not in request.files:
        return jsonify({"error": "No file field 'resume' in request."}), 400

    file = request.files["resume"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Upload PNG, JPG, WEBP, or BMP."}), 400

    ext       = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"{uuid.uuid4().hex}.{ext}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(file_path)

    # initialise all variables so they're always defined even if try block crashes
    raw_text  = ""
    has_text  = False
    cnn_result = None
    skills, domain_kw, jobs, questions = [], "Unknown", [], []
    exp_words, exp_score = 0, 0

    try:
        raw_text = extract_text_from_image(file_path)
        has_text = bool(raw_text.strip())

        if has_text:
            skills    = detect_skills_from_text(raw_text)
            domain_kw = detect_domain(skills).title()   # single source: logic.py DOMAIN_SKILL_MAP
            jobs      = match_jobs(skills)
            questions = get_questions(skills)
            exp_words = len(raw_text.split())
            exp_score = 3 if exp_words > 600 else 2 if exp_words > 200 else 1

        cnn_result = cnn_predict(file_path)

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    if not has_text and cnn_result is None:
        return jsonify({
            "error": (
                "Could not extract any information. "
                "Install pytesseract for OCR, or train the CNN model first."
            )
        }), 422

    return jsonify({
        "keyword": {
            "skills":              skills,
            "domain":              domain_kw,
            "experience_score":    exp_score,
            "recommended_jobs":    jobs,
            "interview_questions": questions,
            "words_extracted":     exp_words,
            "ocr_available":       has_text,
        },
        "cnn": cnn_result,
    })


@app.route("/profile", methods=["POST"])
def profile_builder():
    """
    Module 2 — Profile Builder.
    Accepts free-text skill input in addition to the predefined list.
    """
    body   = request.get_json(silent=True) or {}
    skills = body.get("skills", [])
    years  = body.get("years_of_experience", 0)
    domain = body.get("domain", "technical")

    extra_text = body.get("skills_text", "")
    if extra_text:
        extra_skills = detect_skills_from_text(extra_text)
        for s in extra_skills:
            if s not in skills:
                skills.append(s)

    if not isinstance(skills, list) or not skills:
        return jsonify({"error": "'skills' must be a non-empty list."}), 400

    exp_score = (
        3 if years >= 10 else
        2 if years >= 5  else
        1 if years >= 2  else
        0
    )
    profile = logic_build_profile(skills=skills, years_of_experience=years, domain=domain)

    return jsonify({
        "skills":              skills,
        "domain":              domain,
        "years":               years,
        "recommended_jobs":    [[j.title, round(j.score)] for j in profile.recommended_jobs],
        "interview_questions": [q for q in profile.interview_questions],
        "salary_hints":        {j.title: j.avg_salary_lpa for j in profile.recommended_jobs},
    })


@app.route("/skill-gap", methods=["POST"])
def skill_gap():
    """
    Module 3 — Skill Gap Checker.

    Accepts either:
      - target_role     : any free-text role name (e.g. "AI Engineer")
      - target_job      : what index.html runGapAnalysis() actually sends
      - target_job_key  : legacy dropdown key

    Resolution order in logic.py: exact → case-insensitive → legacy key → fuzzy partial.
    """
    body        = request.get_json(silent=True) or {}
    user_skills = body.get("skills", [])

    target_role = (
        body.get("target_role")
        or body.get("target_job")
        or JOB_REQUIREMENTS.get(body.get("target_job_key", ""), {}).get("label")
        or body.get("target_job_key", "")
    )

    if not target_role:
        return jsonify({"error": "Provide 'target_role' (any role name) or 'target_job_key'."}), 400

    gap = skill_gap_analysis(user_skills, target_role)

    if not gap.skills_have and not gap.skills_missing:
        return jsonify({"error": f"Role '{target_role}' not found in the job database."}), 404

    return jsonify({
        "target_label":  gap.target_role,
        "have":          gap.skills_have,
        "missing":       gap.skills_missing,
        "match_percent": gap.match_score,
        "ready":         gap.is_ready,
    })


@app.route("/job-quality", methods=["POST"])
def job_quality():
    """
    Module 4 — Job Quality Evaluator.
    Uses evaluate_job_quality() from logic.py for the full 6-tier verdict system:
    Worst → Bad → Average → Good → Excellent → Outstanding

    FIX #4: verdict strings returned here are sourced directly from logic.py's
    QualityResult, so they will always match the frontend's COLOR_MAP as long as
    the frontend COLOR_MAP keys match QUALITY_VERDICTS above.
    """
    body      = request.get_json(silent=True) or {}
    salary    = float(body.get("salary_lpa", 0))
    growth    = int(body.get("growth_rating", 1))
    work_life = int(body.get("work_life_rating", 1))
    location  = int(body.get("location_rating", 1))

    result = evaluate_job_quality(
        salary_lpa=salary,
        growth_rating=growth,
        work_life_rating=work_life,
        location_rating=location,
    )

    return jsonify({
        "verdict":     result.verdict,
        "score":       result.score,
        "overall_pct": result.overall_pct,
        "breakdown":   result.breakdown,
    })


@app.route("/career-growth", methods=["POST"])
def career_growth():
    """
    Module 5 — Career Growth Simulator.

    FIX #3: Previously this endpoint existed but the frontend computed growth
    entirely in JavaScript and never called it — making it dead code.
    Now it uses predict_career_growth() from logic.py (the canonical formula)
    and returns a trajectory the frontend can optionally consume, keeping
    server and client logic in sync.
    """
    body          = request.get_json(silent=True) or {}
    current_score = float(body.get("current_score", 40))
    learning_rate = float(body.get("learning_rate", 1.5))
    consistency   = float(body.get("consistency", 1.0))
    months        = int(body.get("months", 12))

    result = predict_career_growth(
        current_score=current_score,
        learning_rate=learning_rate,
        consistency=consistency,
        months=months,
    )

    return jsonify({
        "trajectory":  [pt.skill_score for pt in result.trajectory],
        "final_score": result.final_score,
        "total_gain":  result.total_gain,
        "avg_monthly": result.avg_monthly_gain,
    })



@app.route("/career-readiness", methods=["POST"])
def career_readiness():
    """
    Module 5 - Career Readiness Predictor (Logistic Regression).
    Predicts whether the user will reach target skill score in given timeframe.
    """
    body          = request.get_json(silent=True) or {}
    current_score = float(body.get("current_score", 40))
    learning_rate = float(body.get("learning_rate", 1.5))
    consistency   = float(body.get("consistency", 1.0))
    months        = int(body.get("months", 12))
    target_score  = float(body.get("target_score", 80))

    result = predict_career_readiness(
        current_score=current_score,
        learning_rate=learning_rate,
        consistency=consistency,
        months=months,
        target_score=target_score,
    )
    return jsonify(result)


@app.route("/career-path", methods=["POST"])
def career_path():
    """
    Module 6 — Career Path (BFS graph).

    Uses the full CAREER_GRAPH (80+ nodes) from logic.py.
    Accepts free-text start and goal; matching is case-insensitive.
    Returns the shortest path as a list of role strings, or [] if unreachable.
    """
    body  = request.get_json(silent=True) or {}
    start = (body.get("start") or "").strip()
    goal  = (body.get("goal") or "").strip()

    if not start or not goal:
        return jsonify({"error": "Provide both 'start' and 'goal' role names."}), 400

    path = find_career_path(start, goal)

    return jsonify({
        "start": start,
        "goal":  goal,
        "path":  path,
        "found": bool(path),
    })


@app.route("/career-path/nodes", methods=["GET"])
def career_path_nodes():
    """Return all role names available in the career graph (useful for autocomplete)."""
    return jsonify({"nodes": list_career_graph_nodes()})


@app.route("/career-agent", methods=["POST"])
def career_agent_route():
    """
    Module 7 — Career Agent.

    Returns:
      - goal
      - phase
      - roadmap               : ordered learning roadmap for the target role
      - recommended_actions   : personalised actions based on missing skills
      - skill_prerequisites   : prerequisite skills to learn first
      - matched_skills        : skills the user already has for the target role
      - missing_skills        : skills still needed (alias for frontend renderCareerAgent)

    Accepts free-text 'goal' — no dropdown needed.
    """
    body   = request.get_json(silent=True) or {}
    skills = body.get("skills", [])
    goal   = (body.get("goal") or "").strip()

    if not goal:
        return jsonify({"error": "Provide a 'goal' (e.g. 'ML Engineer', 'AI Engineer')."}), 400

    # Allow free-text skill extraction alongside chip-selected skills
    skills_text = body.get("skills_text", "")
    if skills_text:
        extra = detect_skills_from_text(skills_text)
        for s in extra:
            if s not in skills:
                skills.append(s)

    result = career_agent(skills, goal)

    # Derive matched_skills and missing_skills for the frontend's renderCareerAgent()
    target_skills: list[str] = []
    for title, meta in JOB_DB.items():
        if title.lower() == goal.lower():
            target_skills = meta.get("skills", [])
            break
    result["matched_skills"] = [s for s in skills if s in target_skills]
    result["missing_skills"]  = [s for s in target_skills if s not in skills]

    # Normalise roadmap entries to [{title, description, duration}] objects
    # so frontend renderCareerAgent() can read item.title and item.description
    if isinstance(result.get("roadmap"), list):
        result["roadmap"] = [
            {"title": step, "description": "", "duration": ""}
            if isinstance(step, str) else step
            for step in result["roadmap"]
        ]

    # Normalise recommended_actions to [{action, reason}] objects
    if isinstance(result.get("recommended_actions"), list):
        result["recommended_actions"] = [
            {"action": a, "reason": ""}
            if isinstance(a, str) else a
            for a in result["recommended_actions"]
        ]

    # Add summary so frontend renderCareerAgent() summary section is populated
    matched = result.get("matched_skills", [])
    missing = result.get("missing_skills", [])
    phase   = result.get("phase", "")
    if missing:
        result["summary"] = (
            f"You are at the <strong>{phase}</strong> phase toward <strong>{goal}</strong>. "
            f"You already have {len(matched)} of the required skills. "
            f"Focus on acquiring: {', '.join(missing[:4])}{'...' if len(missing) > 4 else ''}. "
            "Follow the roadmap steps above to get there."
        )
    else:
        result["summary"] = (
            f"You have all the core skills for <strong>{goal}</strong>! "
            "Focus on deepening expertise and building strong portfolio projects to stand out."
        )

    return jsonify(result)


# ════════════════════════════════════════════════════════════
# Module 8 — Search Visualizer
# ════════════════════════════════════════════════════════════

@app.route("/search-viz", methods=["POST"])
def search_viz():
    """
    Module 8 — Search Visualizer.

    Runs one of six search algorithms on the 12-node career graph
    and returns the full step-by-step trace to the frontend.

    Request body (JSON):
        algo  : 'bfs' | 'dfs' | 'astar' | 'aostar' | 'minimax' | 'alphabeta'
        start : integer node id  (0–11)
        goal  : integer node id  (0–11)

    Response:
        algo, start, goal, found, path, path_labels,
        nodes  — [{id, label, h}, ...]
        steps  — [{step_num, action, node_id, node_label, detail,
                   visited, queued, pruned, path, depth, extra}, ...]
    """
    body  = request.get_json(silent=True) or {}
    algo  = (body.get("algo") or "bfs").strip().lower()
    start = body.get("start", 0)
    goal  = body.get("goal",  11)

    try:
        start = int(start)
        goal  = int(goal)
    except (TypeError, ValueError):
        return jsonify({"error": "'start' and 'goal' must be integers (0–11)."}), 400

    result = run_search_visualizer(algo, start, goal)

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


@app.route("/sv-graph", methods=["GET"])
def sv_graph():
    """
    Returns the static graph structure (nodes + edges + algorithm list).
    Called once by the frontend on page load to initialise the canvas.

    NOTE: index.html currently uses a hardcoded SV_NODES/SV_EDGES mirror of
    this data rather than fetching it — this endpoint exists for future use
    and for external tooling. No change needed in the frontend for this.
    """
    return jsonify(get_sv_graph_info())


# ════════════════════════════════════════════════════════════
# Startup
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    load_cnn()
    app.run(debug=True)
    