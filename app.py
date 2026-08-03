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
    recommend_jobs,                                # Single source of truth for job matching
    generate_interview_questions,                  # Single source of truth for interview Qs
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

# Cap uploads so a large file can't exhaust memory.
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ════════════════════════════════════════════════════════════
# Input coercion helpers
#
# FIX (C3): routes used to call float()/int() straight on request JSON with no
# guard, so {"salary_lpa":"abc"}, {"years_of_experience":"ten"} and
# {"skills":null} each returned a 500 with a full stack trace — and an
# interactive debugger console, since the app ran with debug=True.
# These helpers coerce safely and clamp to the valid range.
# ════════════════════════════════════════════════════════════

class BadInput(Exception):
    """Raised when a request field cannot be coerced; becomes a 400."""


def as_float(body: dict, key: str, default: float,
             lo: float | None = None, hi: float | None = None) -> float:
    raw = body.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise BadInput(f"'{key}' must be a number, got {raw!r}.")
    if val != val or val in (float("inf"), float("-inf")):
        raise BadInput(f"'{key}' must be a finite number.")
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val


def as_int(body: dict, key: str, default: int,
           lo: int | None = None, hi: int | None = None) -> int:
    raw = body.get(key, default)
    if raw is None or raw == "":
        raw = default
    try:
        val = int(float(raw))
    except (TypeError, ValueError):
        raise BadInput(f"'{key}' must be a whole number, got {raw!r}.")
    if lo is not None:
        val = max(lo, val)
    if hi is not None:
        val = min(hi, val)
    return val


def as_skill_list(body: dict, key: str = "skills") -> list[str]:
    """Always returns a clean list of non-empty strings, never None."""
    raw = body.get(key) or []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise BadInput(f"'{key}' must be a list of skill names.")
    out, seen = [], set()
    for item in raw:
        if not isinstance(item, str):
            continue
        name = item.strip()[:80]
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


@app.errorhandler(BadInput)
def _handle_bad_input(err):
    return jsonify({"error": str(err)}), 400


@app.errorhandler(413)
def _handle_too_large(err):
    return jsonify({"error": "File too large. Maximum upload size is 10 MB."}), 413


@app.errorhandler(500)
def _handle_500(err):
    log.exception("Unhandled server error")
    return jsonify({"error": "Internal server error. Check the server log."}), 500


# ════════════════════════════════════════════════════════════
# CNN  —  loaded once at startup
# ════════════════════════════════════════════════════════════

CNN_MODEL    = None
CNN_IMG_SIZE = 224
CNN_CLASS_NAMES = ["non_technical", "technical"]

# FIX (M6): load failures used to be logged and forgotten, so a broken TensorFlow
# install looked identical to "no model file". The reason is now kept and exposed
# through /meta so the UI can say what actually went wrong.
CNN_STATUS = {"active": False, "reason": "not loaded yet"}


def load_cnn():
    global CNN_MODEL
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "resume_model.keras")
    if not os.path.exists(model_path):
        CNN_MODEL = None
        CNN_STATUS.update(active=False,
                          reason=f"Model file not found: {os.path.basename(model_path)}")
        log.info("CNN model not found (%s) — running in keyword-only mode.", model_path)
        return
    try:
        import tensorflow as tf
        CNN_MODEL = tf.keras.models.load_model(model_path)
        CNN_STATUS.update(active=True, reason="loaded")
        log.info("CNN model loaded from %s", model_path)
    except Exception as e:
        CNN_MODEL = None
        # Surface the real cause. A protobuf version mismatch shows up here.
        CNN_STATUS.update(active=False,
                          reason=f"{type(e).__name__}: {e}"[:300])
        log.warning("Could not load CNN model: %s", e)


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

# FIX (L1): app.py used to define its own match_jobs() and get_questions(),
# duplicating recommend_jobs() and generate_interview_questions() in logic.py with
# a DIFFERENT formula. The Resume Analyzer (Module 1) and the Profile Builder
# (Module 2) therefore gave different job matches for identical skills — Module 1
# ranked 'Jr. Data Engineer 67%' where Module 2 ranked 'Software Engineer 65%' and
# didn't list it at all. Both modules now call the same logic.py functions, so
# there is exactly one definition of "how well do I fit this job".


def match_jobs(skills: list, experience_score: int = 0, top_n: int = 4) -> list:
    """
    Thin adapter: logic.recommend_jobs() -> [[title, pct], ...] for the frontend.
    All scoring lives in logic.py.
    """
    domain = detect_domain(skills)
    matches = recommend_jobs(skills, experience_score, domain, top_n=top_n)
    return [[m.title, round(m.score)] for m in matches]


def get_questions(skills: list, domain: str = "technical", n: int = 5) -> list:
    """Thin adapter over logic.generate_interview_questions()."""
    return generate_interview_questions(skills, domain, max_questions=n)


# FIX (L3): the Tesseract path was hardcoded to one Windows install location,
# which breaks on every other machine. It is now configurable via the
# TESSERACT_CMD environment variable, falling back to the usual Windows path
# and then to whatever is on PATH.
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)


def _ocr_available() -> bool:
    """True only if both pytesseract AND the Tesseract binary are usable."""
    try:
        import pytesseract
        if TESSERACT_CMD and os.path.exists(TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_text_from_image(path: str) -> str:
    try:
        from PIL import Image
        import pytesseract
        if TESSERACT_CMD and os.path.exists(TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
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
        # FIX (M6) — expose WHY the CNN is unavailable instead of failing silently
        "cnn_status":       CNN_STATUS["reason"],
        "ocr_available":    _ocr_available(),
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
            domain    = detect_domain(skills)           # single source: logic.py DOMAIN_SKILL_MAP
            domain_kw = domain.title()
            exp_words = len(raw_text.split())
            exp_score = 3 if exp_words > 600 else 2 if exp_words > 200 else 1
            # Same matcher and same question bank as Module 2 (see FIX L1 above).
            jobs      = match_jobs(skills, experience_score=exp_score)
            questions = get_questions(skills, domain)

        cnn_result = cnn_predict(file_path)

    finally:
        # FIX (M5): this used to be an unguarded os.remove inside finally. It runs
        # AFTER the analysis succeeded, so a locked file — routine on Windows with
        # OneDrive sync or antivirus scanning the upload — raised and turned a
        # good result into a 500. Cleanup failure must never destroy the response.
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except OSError as e:
            log.warning("Could not delete temp upload %s: %s", file_path, e)

    if not has_text and cnn_result is None:
        return jsonify({
            "error": (
                "Could not read this image. "
                + ("The CNN model is unavailable (" + CNN_STATUS["reason"] + "). "
                   if not CNN_STATUS["active"] else "")
                + "For text extraction, install Tesseract OCR and the pytesseract "
                  "package, or try a sharper, higher-contrast image."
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
    # FIX (C3): validate and coerce BEFORE using the values. Previously
    # skills.append() ran before the isinstance check, so a string or null
    # 'skills' field crashed, and a non-numeric 'years_of_experience' hit
    # an unguarded comparison and returned a 500.
    skills = as_skill_list(body)
    years  = as_int(body, "years_of_experience", 0, lo=0, hi=60)
    domain = str(body.get("domain") or "technical")[:40]

    extra_text = body.get("skills_text") or ""
    if isinstance(extra_text, str) and extra_text.strip():
        for s in detect_skills_from_text(extra_text):
            if s not in skills:
                skills.append(s)

    if not skills:
        return jsonify({"error": "Select at least one skill, or describe your skills in the text box."}), 400

    # FIX (L2): the local exp_score was computed and never used —
    # build_profile() derives it from years internally.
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
    user_skills = as_skill_list(body)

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
    # FIX (C3 + H5): coerce safely and clamp to the valid domain. Raw float()/int()
    # on request JSON returned a 500 for {"salary_lpa":"abc"}, and unclamped
    # ratings let growth_rating=999 through to produce a nonsense score.
    salary    = as_float(body, "salary_lpa",       0, lo=0,  hi=1000)
    growth    = as_int(body,   "growth_rating",    1, lo=1,  hi=5)
    work_life = as_int(body,   "work_life_rating", 1, lo=1,  hi=5)
    location  = as_int(body,   "location_rating",  1, lo=1,  hi=5)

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
    # FIX (C3 + M1): months was unbounded — months=100000 built a 100,000-point
    # trajectory and serialised the whole thing as JSON.
    current_score = as_float(body, "current_score", 40,  lo=0,   hi=100)
    learning_rate = as_float(body, "learning_rate", 1.5, lo=0,   hi=10)
    consistency   = as_float(body, "consistency",   1.0, lo=0,   hi=1)
    months        = as_int(body,   "months",        12,  lo=1,   hi=120)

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
    current_score = as_float(body, "current_score", 40,  lo=0,  hi=100)
    learning_rate = as_float(body, "learning_rate", 1.5, lo=0,  hi=10)
    consistency   = as_float(body, "consistency",   1.0, lo=0,  hi=1)
    months        = as_int(body,   "months",        12,  lo=1,  hi=120)
    target_score  = as_float(body, "target_score",  80,  lo=0,  hi=100)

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
    start = str(body.get("start") or "").strip()[:120]
    goal  = str(body.get("goal") or "").strip()[:120]

    if not start or not goal:
        return jsonify({"error": "Provide both 'start' and 'goal' role names."}), 400

    path  = find_career_path(start, goal)
    nodes = list_career_graph_nodes()

    # FIX (M3): an empty path used to render as a blank panel with no explanation.
    # The career graph is a forward-only ladder, so most role pairs genuinely have
    # no route. Tell the user which of the two roles is the problem.
    reason = ""
    if not path:
        lower = {n.lower() for n in nodes}
        if start.lower() not in lower and goal.lower() not in lower:
            reason = f"Neither '{start}' nor '{goal}' is in the career graph."
        elif start.lower() not in lower:
            reason = f"'{start}' is not in the career graph."
        elif goal.lower() not in lower:
            reason = f"'{goal}' is not in the career graph."
        else:
            reason = (f"No forward route from '{start}' to '{goal}'. The graph only "
                      f"models upward moves, so lateral or backward transitions "
                      f"aren't represented.")

    return jsonify({
        "start":  start,
        "goal":   goal,
        "path":   path,
        "found":  bool(path),
        "reason": reason,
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
    # FIX (C3): {"skills": null} used to reach `s not in skills` and raise
    # TypeError -> 500. as_skill_list() always returns a list.
    skills = as_skill_list(body)
    goal   = str(body.get("goal") or "").strip()[:120]

    if not goal:
        return jsonify({"error": "Provide a 'goal' (e.g. 'ML Engineer', 'AI Engineer')."}), 400

    # Allow free-text skill extraction alongside chip-selected skills
    skills_text = body.get("skills_text") or ""
    if isinstance(skills_text, str) and skills_text.strip():
        for s in detect_skills_from_text(skills_text):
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
    # FIX (H3): the summary used to embed raw HTML <strong> tags around the
    # user-supplied goal, and the frontend injected it with innerHTML — a direct
    # XSS vector. The summary is now plain text and the frontend escapes it.
    if missing:
        result["summary"] = (
            f"You are at the {phase} phase toward {goal}. "
            f"You already have {len(matched)} of the required skills. "
            f"Focus on acquiring: {', '.join(missing[:4])}{'...' if len(missing) > 4 else ''}. "
            "Follow the roadmap steps above to get there."
        )
    else:
        result["summary"] = (
            f"You have all the core skills for {goal}. "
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
    algo  = str(body.get("algo") or "bfs").strip().lower()
    # Coerce safely, but reject out-of-range ids rather than silently clamping —
    # a request for node 99 is a caller bug worth reporting.
    start = as_int(body, "start", 0)
    goal  = as_int(body, "goal",  11)
    if not (0 <= start <= 11) or not (0 <= goal <= 11):
        return jsonify({"error": f"Node ids must be 0–11. Got start={start}, goal={goal}"}), 400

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

# FIX (M4): load_cnn() used to sit inside the `if __name__ == "__main__"` block,
# so under `flask run`, gunicorn or waitress it never fired — the CNN silently
# stayed disabled with no error anywhere. Loading at import time means every way
# of starting the app gets the model.
load_cnn()

if __name__ == "__main__":
    # FIX (C3): debug=True exposes an interactive Python console in the browser on
    # any unhandled exception. Enable it deliberately via FLASK_DEBUG=1, not by default.
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    port  = int(os.environ.get("PORT", 5000))
    url   = f"http://127.0.0.1:{port}"

    print("\n" + "=" * 58)
    print("  HireAI — Job Intelligence System")
    print("=" * 58)
    print(f"  OCR (Tesseract) : {'available' if _ocr_available() else 'NOT available'}")
    print(f"  CNN model       : {CNN_STATUS['reason']}")
    print(f"  Open in browser : {url}")
    print("=" * 58 + "\n")

    # Open the browser automatically — Flask only prints a URL otherwise.
    if not debug:
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    app.run(debug=debug, port=port)