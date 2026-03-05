from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import json
import re
import os

# ─────────────────────────────────────────────────────────────
# OPTIONAL AI IMPORTS
# ─────────────────────────────────────────────────────────────
GROQ_AVAILABLE     = False
MEDSPACY_AVAILABLE = False
SCAN_AVAILABLE     = False
nlp_pipeline       = None

import sys, collections, collections.abc
for _n in dir(collections.abc):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

try:
    from groq import Groq
    GROQ_AVAILABLE = True
    print("✅ Groq loaded")
except ImportError:
    print("⚠️  groq not installed  →  pip install groq")

try:
    import medspacy
    from medspacy.target_matcher import TargetRule

    def _build_nlp():
        nlp = medspacy.load(enable=["medspacy_target_matcher", "medspacy_context"])
        rules = [
            TargetRule("diabetes mellitus",      "DIAGNOSIS"),
            TargetRule("type 2 diabetes",        "DIAGNOSIS"),
            TargetRule("hypertension",           "DIAGNOSIS"),
            TargetRule("atrial fibrillation",    "DIAGNOSIS"),
            TargetRule("pneumonia",              "DIAGNOSIS"),
            TargetRule("myocardial infarction",  "DIAGNOSIS"),
            TargetRule("heart attack",           "DIAGNOSIS"),
            TargetRule("stroke",                 "DIAGNOSIS"),
            TargetRule("asthma",                 "DIAGNOSIS"),
            TargetRule("COPD",                   "CHRONIC_CONDITION"),
            TargetRule("chronic kidney disease", "CHRONIC_CONDITION"),
            TargetRule("heart failure",          "CHRONIC_CONDITION"),
            TargetRule("metformin",              "MEDICATION"),
            TargetRule("lisinopril",             "MEDICATION"),
            TargetRule("atorvastatin",           "MEDICATION"),
            TargetRule("aspirin",                "MEDICATION"),
            TargetRule("warfarin",               "MEDICATION"),
            TargetRule("ibuprofen",              "MEDICATION"),
            TargetRule("penicillin",             "ALLERGEN"),
            TargetRule("sulfa",                  "ALLERGEN"),
            TargetRule("latex",                  "ALLERGEN"),
            TargetRule("HbA1c",                  "LAB_TEST"),
            TargetRule("glucose",                "LAB_TEST"),
            TargetRule("creatinine",             "LAB_TEST"),
            TargetRule("cholesterol",            "LAB_TEST"),
            TargetRule("appendectomy",           "SURGERY"),
            TargetRule("hip replacement",        "SURGERY"),
            TargetRule("CABG",                   "SURGERY"),
        ]
        nlp.get_pipe("medspacy_target_matcher").add(rules)
        return nlp

    nlp_pipeline       = _build_nlp()
    MEDSPACY_AVAILABLE = True
    print("✅ medspaCy loaded")
except Exception as e:
    print(f"⚠️  medspaCy not available: {e}")

try:
    from scan import ocr_from_bytes, load_model
    SCAN_AVAILABLE = True
    print("✅ scan.py (TrOCR) loaded")
    # Pre-load model in background on startup
    import threading
    threading.Thread(target=load_model, daemon=True).start()
except ImportError as e:
    print(f"⚠️  scan.py not available: {e}")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff", "tif", "webp"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────────────────────
# NLP HELPERS
# ─────────────────────────────────────────────────────────────
def run_medspacy(text: str) -> dict:
    empty = {"diagnoses": [], "chronic_conditions": [], "medications": [],
             "allergies": [], "lab_tests": [], "surgical_history": []}
    if not MEDSPACY_AVAILABLE or nlp_pipeline is None:
        return empty
    try:
        doc = nlp_pipeline(text)
        label_map = {
            "DIAGNOSIS": "diagnoses", "CHRONIC_CONDITION": "chronic_conditions",
            "MEDICATION": "medications", "ALLERGEN": "allergies",
            "LAB_TEST": "lab_tests", "SURGERY": "surgical_history",
        }
        for ent in doc.ents:
            if getattr(ent._, "is_negated", False):
                continue
            bucket = label_map.get(ent.label_)
            if bucket:
                empty[bucket].append(ent.text)
    except Exception as e:
        print(f"medspaCy error: {e}")
    return empty


def run_groq_analysis(patient_text: str, medspacy_result: dict) -> dict:
    if not GROQ_AVAILABLE:
        return {}
    try:
        client = Groq(api_key=GROQ_API_KEY)
        prompt = f"""
You are a clinical NLP assistant. Analyze this patient data and return ONLY valid JSON.

Return this exact format:
{{
  "diagnoses":          [{{"name": "", "status": "current|historical", "severity": ""}}],
  "chronic_conditions": [{{"name": "", "status": "current|historical"}}],
  "medications":        [{{"name": "", "dose": "", "frequency": ""}}],
  "allergies":          [{{"substance": "", "reaction": ""}}],
  "lab_results":        [{{"test": "", "value": "", "unit": "", "flag": "normal|high|low|unknown"}}],
  "surgical_history":   [{{"procedure": "", "approximate_date": ""}}],
  "risk_level":         "low|moderate|high|critical",
  "risk_reasons":       [""],
  "suggestions":        [""],
  "outcome_risks":      [""],
  "clinical_reasoning": ""
}}

Patient Data:
{patient_text}

Already extracted by medspaCy:
{json.dumps(medspacy_result)}

Return only JSON. No markdown. No explanation.
"""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1500,
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        print(f"Groq error: {e}")
        return {}


def rule_based_fallback(patient: dict, records) -> dict:
    age      = int(patient["age"]) if patient["age"] else 0
    all_text = " ".join(
        [(r["symptoms"] or "") + " " + (r["diagnosis"] or "") for r in records]
    ).lower()
    risks, suggest, level = [], [], "low"
    if age >= 60:
        risks.append("Elevated cardiovascular risk (age ≥ 60)")
        suggest.append("Annual ECG & lipid panel")
        level = "moderate"
    if "diabetes" in all_text or "glucose" in all_text:
        risks.append("Diabetic complication risk")
        suggest.append("Monitor HbA1c every 3 months")
        level = "high"
    if "chest" in all_text and "pain" in all_text:
        risks.append("Chest pain – cardiac event possible")
        suggest.append("Urgent cardiology referral")
        level = "critical"
    if "hypertension" in all_text:
        risks.append("Hypertension history")
        suggest.append("Daily BP monitoring")
        if level == "low":
            level = "moderate"
    if not risks:
        risks   = ["No high-risk indicators in current records"]
        suggest = ["Continue routine follow-up"]
    return {
        "risk_level": level, "risk_reasons": risks, "suggestions": suggest,
        "outcome_risks": [], "clinical_reasoning": "Rule-based (AI engine offline)",
        "diagnoses": [], "medications": [], "allergies": [],
        "lab_results": [], "surgical_history": [],
    }


# ─────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "mediai-hackathon-secret-2025"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload


def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


# ── HOME ──────────────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for("login"))


# ── REGISTER ─────────────────────────────────────────────────
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username  = request.form.get("username", "").strip()
        password  = request.form.get("password", "").strip()
        full_name = request.form.get("full_name", "").strip()
        specialty = request.form.get("specialty", "").strip()
        if not username or not password:
            flash("Username and password are required.")
            return render_template("register.html")
        try:
            conn = get_db()
            conn.execute(
                "INSERT INTO doctors (username, password, full_name, specialty) VALUES (?,?,?,?)",
                (username, password, full_name, specialty)
            )
            conn.commit()
            conn.close()
            flash("Account created! Please log in.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists.")
    return render_template("register.html")


# ── LOGIN ─────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        conn = get_db()
        user = conn.execute(
            "SELECT * FROM doctors WHERE username=? AND password=?",
            (username, password)
        ).fetchone()
        conn.close()
        if user:
            session["username"]  = user["username"]
            session["full_name"] = user["full_name"]
            session["specialty"] = user["specialty"]
            return redirect(url_for("patients"))
        flash("Wrong username or password.")
    return render_template("login.html")


# ── LOGOUT ───────────────────────────────────────────────────
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── PATIENTS DASHBOARD ───────────────────────────────────────
@app.route("/patients", methods=["GET", "POST"])
def patients():
    if "username" not in session:
        return redirect(url_for("login"))
    if request.method == "POST":
        conn = get_db()
        conn.execute(
            """INSERT INTO patients
               (first_name, last_name, age, gender, blood_type, phone, address, notes, doctor_username)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                request.form.get("first_name", "").strip(),
                request.form.get("last_name", "").strip(),
                request.form.get("age", "").strip(),
                request.form.get("gender", "").strip(),
                request.form.get("blood_type", "").strip(),
                request.form.get("phone", "").strip(),
                request.form.get("address", "").strip(),
                request.form.get("notes", "").strip(),
                session["username"]
            )
        )
        conn.commit()
        conn.close()
        flash("Patient added successfully.")
        return redirect(url_for("patients"))

    search = request.args.get("q", "").strip()
    conn   = get_db()
    if search:
        rows = conn.execute(
            """SELECT * FROM patients
               WHERE (first_name LIKE ? OR last_name LIKE ? OR phone LIKE ?)
               ORDER BY id DESC""",
            (f"%{search}%", f"%{search}%", f"%{search}%")
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM patients ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("patients.html", patients=rows, search=search)


# ── PATIENT DETAIL ───────────────────────────────────────────
@app.route("/patient/<int:patient_id>", methods=["GET", "POST"])
def patient_detail(patient_id):
    if "username" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    if request.method == "POST":
        action = request.form.get("action")

        if action == "add_record":
            conn.execute(
                """INSERT INTO medical_records
                   (patient_id, doctor_username, visit_date, symptoms, diagnosis,
                    treatment, prescription, doctor_notes, vitals)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    patient_id, session["username"],
                    request.form.get("visit_date", ""),
                    request.form.get("symptoms", ""),
                    request.form.get("diagnosis", ""),
                    request.form.get("treatment", ""),
                    request.form.get("prescription", ""),
                    request.form.get("doctor_notes", ""),
                    request.form.get("vitals", ""),
                )
            )
            conn.commit()
            flash("Medical record added.")

        elif action == "add_alert":
            conn.execute(
                "INSERT INTO alerts (patient_id, doctor_username, message, alert_type) VALUES (?,?,?,?)",
                (patient_id, session["username"],
                 request.form.get("alert_message", ""),
                 request.form.get("alert_type", "info"))
            )
            conn.commit()
            flash("Alert created.")

        elif action == "dismiss_alert":
            conn.execute("UPDATE alerts SET dismissed=1 WHERE id=?",
                         (request.form.get("alert_id"),))
            conn.commit()

        conn.close()
        return redirect(url_for("patient_detail", patient_id=patient_id))

    patient    = conn.execute("SELECT * FROM patients WHERE id=?", (patient_id,)).fetchone()
    records    = conn.execute(
        "SELECT * FROM medical_records WHERE patient_id=? ORDER BY visit_date DESC",
        (patient_id,)
    ).fetchall()
    alerts     = conn.execute(
        "SELECT * FROM alerts WHERE patient_id=? AND dismissed=0 ORDER BY created_at DESC",
        (patient_id,)
    ).fetchall()
    prediction = conn.execute(
        "SELECT * FROM ai_predictions WHERE patient_id=? ORDER BY created_at DESC LIMIT 1",
        (patient_id,)
    ).fetchone()
    conn.close()

    if not patient:
        flash("Patient not found.")
        return redirect(url_for("patients"))

    return render_template(
        "patient_detail.html",
        patient=patient, records=records,
        alerts=alerts, prediction=prediction,
        scan_available=SCAN_AVAILABLE
    )


# ── OCR SCAN ENDPOINT ────────────────────────────────────────
@app.route("/api/scan", methods=["POST"])
def api_scan():
    """
    Accepts a multipart image upload, runs TrOCR on it,
    returns structured JSON for the front-end to pre-fill the form.
    """
    if "username" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    if not SCAN_AVAILABLE:
        return jsonify({
            "error": "OCR engine not available. Run: pip install transformers torch torchvision pillow"
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not allowed. Use: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    try:
        image_bytes = file.read()
        result = ocr_from_bytes(image_bytes, file.filename)

        if not result["success"]:
            return jsonify({"error": result.get("error", "OCR failed")}), 500

        return jsonify({
            "success":    True,
            "raw_text":   result["raw_text"],
            "lines":      result["lines"],
            "structured": result["structured"],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── AI PREDICTION ────────────────────────────────────────────
@app.route("/api/predict/<int:patient_id>", methods=["POST"])
def predict(patient_id):
    if "username" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    conn    = get_db()
    patient = conn.execute("SELECT * FROM patients WHERE id=?", (patient_id,)).fetchone()
    records = conn.execute(
        "SELECT * FROM medical_records WHERE patient_id=? ORDER BY visit_date DESC LIMIT 5",
        (patient_id,)
    ).fetchall()

    if not patient:
        conn.close()
        return jsonify({"error": "Patient not found"}), 404

    patient_text = (
        f"Patient: {patient['first_name']} {patient['last_name']}\n"
        f"Age: {patient['age']}\nGender: {patient['gender']}\n"
        f"Blood Type: {patient['blood_type']}\nNotes: {patient['notes'] or ''}\n"
    )
    for r in records:
        patient_text += (
            f"\nVisit: {r['visit_date']}\nSymptoms: {r['symptoms'] or ''}\n"
            f"Diagnosis: {r['diagnosis'] or ''}\nTreatment: {r['treatment'] or ''}\n"
            f"Prescription: {r['prescription'] or ''}\nNotes: {r['doctor_notes'] or ''}\n"
        )

    medspacy_result = run_medspacy(patient_text)
    ai_result       = run_groq_analysis(patient_text, medspacy_result)

    if not ai_result or "risk_level" not in ai_result:
        ai_result = rule_based_fallback(dict(patient), records)

    level   = ai_result.get("risk_level", "low")
    summary = (
        f"AI Risk Assessment for {patient['first_name']} {patient['last_name']}: "
        f"{level.upper()} risk. Based on {len(records)} medical record(s)."
    )
    full_result = {
        "level":       level,
        "risks":       ai_result.get("risk_reasons", []),
        "suggestions": ai_result.get("suggestions", []),
        "outcomes":    ai_result.get("outcome_risks", []),
        "reasoning":   ai_result.get("clinical_reasoning", ""),
        "diagnoses":   ai_result.get("diagnoses", []),
        "medications": ai_result.get("medications", []),
        "allergies":   ai_result.get("allergies", []),
        "lab_results": ai_result.get("lab_results", []),
        "surgeries":   ai_result.get("surgical_history", []),
        "summary":     summary,
    }
    conn.execute(
        "INSERT INTO ai_predictions (patient_id, result_json) VALUES (?,?)",
        (patient_id, json.dumps(full_result))
    )
    conn.commit()
    conn.close()
    return jsonify(full_result)


# ── ALERTS OVERVIEW ──────────────────────────────────────────
@app.route("/alerts")
def alerts():
    if "username" not in session:
        return redirect(url_for("login"))
    conn = get_db()
    rows = conn.execute(
        """SELECT a.*, p.first_name, p.last_name
           FROM alerts a JOIN patients p ON a.patient_id = p.id
           WHERE a.dismissed=0 ORDER BY a.created_at DESC"""
    ).fetchall()
    conn.close()
    return render_template("alerts.html", alerts=rows)


if __name__ == "__main__":
    app.run(debug=True)