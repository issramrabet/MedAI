import sqlite3



conn   = sqlite3.connect("database.db")
cursor = conn.cursor()

# ── DOCTORS ──
cursor.execute("""
CREATE TABLE IF NOT EXISTS doctors (
    username   TEXT PRIMARY KEY,
    password   TEXT NOT NULL,
    full_name  TEXT DEFAULT '',
    specialty  TEXT DEFAULT ''
)
""")

# ── PATIENTS ──
cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    first_name       TEXT NOT NULL,
    last_name        TEXT NOT NULL,
    age              INTEGER,
    gender           TEXT,
    blood_type       TEXT,
    phone            TEXT,
    address          TEXT,
    notes            TEXT,
    doctor_username  TEXT,
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

# ── MEDICAL RECORDS ──
cursor.execute("""
CREATE TABLE IF NOT EXISTS medical_records (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      INTEGER NOT NULL,
    doctor_username TEXT,
    visit_date      TEXT,
    symptoms        TEXT,
    diagnosis       TEXT,
    treatment       TEXT,
    prescription    TEXT,
    doctor_notes    TEXT,
    vitals          TEXT,
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(id)
)
""")

# ── ALERTS ──
cursor.execute("""
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      INTEGER NOT NULL,
    doctor_username TEXT,
    message         TEXT NOT NULL,
    alert_type      TEXT DEFAULT 'info',
    dismissed       INTEGER DEFAULT 0,
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(id)
)
""")

# ── AI PREDICTIONS ──
cursor.execute("""
CREATE TABLE IF NOT EXISTS ai_predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id  INTEGER NOT NULL,
    result_json TEXT,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(id)
)
""")

conn.commit()

# ── Confirm ──
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = [row[0] for row in cursor.fetchall()]
print("Tables in database.db:", tables)
conn.close()
print("Database ready!")