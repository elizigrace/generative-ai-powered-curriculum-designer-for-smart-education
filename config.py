import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATABASE_PATH = os.getenv("DATABASE_PATH", str(DATA_DIR / "smart_education.db"))
MODEL_PATH = MODEL_DIR / "performance_pipeline.joblib"
SAMPLE_DATA_PATH = DATA_DIR / "sample_students.csv"
MAX_CONTENT_LENGTH = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
FEATURES = ["cla1", "cla2", "assignment", "attendance", "previous_score"]
TARGET = "final_score"
DEFAULT_THRESHOLDS = {"remedial": 50, "standard": 70, "advanced": 85}
