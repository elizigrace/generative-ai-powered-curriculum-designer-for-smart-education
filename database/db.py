import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
 id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT,
 subject TEXT NOT NULL DEFAULT 'Computer Science', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(email)
);
CREATE TABLE IF NOT EXISTS assessments (
 id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, cla1 REAL,
 cla2 REAL, assignment REAL, attendance REAL,
 previous_score REAL, final_score REAL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 assessment_values_json TEXT, imputed_features TEXT,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS predictions (
 id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, assessment_id INTEGER, batch_id INTEGER, predicted_score REAL NOT NULL,
 path TEXT NOT NULL, explanation TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS batch_jobs (
 id INTEGER PRIMARY KEY AUTOINCREMENT, input_rows INTEGER NOT NULL,
 valid_rows INTEGER NOT NULL, rejected_rows INTEGER NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS plans (
 id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, subject TEXT NOT NULL,
 topic TEXT NOT NULL, content TEXT NOT NULL, mode TEXT NOT NULL,
 original_content TEXT, edited_content TEXT, structured_json TEXT,
 status TEXT NOT NULL DEFAULT 'draft', updated_at TEXT,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS recommendations (
 id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, assessment_id INTEGER,
 path TEXT NOT NULL, rationale TEXT NOT NULL, evidence_type TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL,
 FOREIGN KEY(assessment_id) REFERENCES assessments(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS quizzes (
 id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, title TEXT NOT NULL,
 subject TEXT NOT NULL, topic TEXT NOT NULL, mode TEXT NOT NULL,
 questions_json TEXT NOT NULL, original_questions_json TEXT, edited_questions_json TEXT,
 status TEXT NOT NULL DEFAULT 'draft', updated_at TEXT,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS curriculum_modules (
 id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id INTEGER NOT NULL,
 module_index INTEGER NOT NULL, title TEXT NOT NULL, duration_minutes INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'upcoming', completed_at TEXT,
 UNIQUE(plan_id,module_index),
 FOREIGN KEY(plan_id) REFERENCES plans(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS quiz_attempts (
 id INTEGER PRIMARY KEY AUTOINCREMENT, quiz_id INTEGER NOT NULL, student_id INTEGER,
 score REAL NOT NULL, answers_json TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
 FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS model_evaluations (
 id INTEGER PRIMARY KEY AUTOINCREMENT, model_version TEXT NOT NULL,
 metrics_json TEXT NOT NULL, trained_at TEXT NOT NULL,
 created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

def init_db(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.executescript(SCHEMA)
        # Small, explicit SQLite schema upgrades for databases created by earlier demo versions.
        additions = {
            "assessments": {"subject": "TEXT NOT NULL DEFAULT 'Computer Science'", "topic": "TEXT", "assessment_date": "TEXT", "assessment_values_json": "TEXT", "imputed_features": "TEXT"},
            "predictions": {"assessment_id": "INTEGER", "batch_id": "INTEGER"},
            "quizzes": {"original_questions_json": "TEXT", "edited_questions_json": "TEXT", "status": "TEXT NOT NULL DEFAULT 'draft'", "updated_at": "TEXT"},
            "plans": {"original_content": "TEXT", "edited_content": "TEXT", "structured_json": "TEXT", "status": "TEXT NOT NULL DEFAULT 'draft'", "updated_at": "TEXT"},
        }
        for table, columns in additions.items():
            present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for column, definition in columns.items():
                if column not in present:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        assessment_columns={row[1]:row for row in conn.execute("PRAGMA table_info(assessments)")}
        if any(assessment_columns.get(c) and assessment_columns[c][3] for c in ("cla1","cla2","assignment","attendance","previous_score")):
            conn.execute("CREATE TABLE assessments_new (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, cla1 REAL, cla2 REAL, assignment REAL, attendance REAL, previous_score REAL, final_score REAL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, assessment_values_json TEXT, imputed_features TEXT, subject TEXT NOT NULL DEFAULT 'Computer Science', topic TEXT, assessment_date TEXT, FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE SET NULL)")
            columns="id,student_id,cla1,cla2,assignment,attendance,previous_score,final_score,created_at,subject,topic,assessment_date"
            conn.execute(f"INSERT INTO assessments_new({columns}) SELECT {columns} FROM assessments")
            conn.execute("DROP TABLE assessments")
            conn.execute("ALTER TABLE assessments_new RENAME TO assessments")
        conn.executescript("CREATE INDEX IF NOT EXISTS idx_assessments_student ON assessments(student_id, created_at); CREATE INDEX IF NOT EXISTS idx_predictions_student ON predictions(student_id, created_at); CREATE INDEX IF NOT EXISTS idx_recommendations_student ON recommendations(student_id, created_at); CREATE INDEX IF NOT EXISTS idx_plans_student ON plans(student_id, created_at);")
        conn.execute("PRAGMA foreign_keys=ON")

@contextmanager
def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
