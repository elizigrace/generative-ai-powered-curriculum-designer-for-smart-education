from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import FEATURES, TARGET, DEFAULT_THRESHOLDS

def clean_frame(frame, require_target=False, column_mapping=None, allow_missing_features=False):
    frame = frame.copy()
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    if column_mapping:
        normalized={str(k).strip().lower().replace(" ", "_"):str(v).strip().lower().replace(" ", "_") for k,v in column_mapping.items() if v}
        frame=frame.rename(columns={source:target for target,source in normalized.items() if source in frame.columns})
    aliases = {"cla_1":"cla1", "cla_1_score":"cla1", "assessment_1":"cla1", "quiz_1":"cla1", "cla_2":"cla2", "cla_2_score":"cla2", "assessment_2":"cla2", "quiz_2":"cla2", "assignment_score":"assignment", "assignment_marks":"assignment", "attendance_percentage":"attendance", "attendance_rate":"attendance", "previous_academic_performance":"previous_score", "previous_performance":"previous_score", "previous_exam_score":"previous_score", "final_exam_score":"final_score", "exam_score":"final_score", "name":"student_name"}
    frame = frame.rename(columns={k:v for k,v in aliases.items() if k in frame.columns and v not in frame.columns})
    available_features=[c for c in FEATURES if c in frame.columns]
    if allow_missing_features and not available_features:
        raise ValueError("Map at least one assessment feature to a recognized model field.")
    missing = [c for c in FEATURES + ([TARGET] if require_target else []) if c not in frame.columns and not (allow_missing_features and c in FEATURES)]
    if missing: raise ValueError("Missing required columns: " + ", ".join(missing))
    if allow_missing_features:
        for c in FEATURES:
            if c not in frame.columns: frame[c]=np.nan
    for c in FEATURES + ([TARGET] if TARGET in frame else []):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
        if c == "attendance": frame.loc[frame[c].between(0, 1, inclusive="both"), c] *= 100
        frame.loc[~frame[c].between(0,100), c] = np.nan
    if require_target: frame = frame.dropna(subset=[TARGET])
    return frame

def train_model(csv_path, model_path):
    frame = clean_frame(pd.read_csv(csv_path), require_target=True)
    frame = frame.dropna(subset=FEATURES)
    if len(frame) < 10: raise ValueError("At least 10 complete labeled rows are required to train.")
    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    preprocess = ColumnTransformer([("numeric", numeric, FEATURES)], remainder="drop")
    pipe = Pipeline([("preprocess", preprocess), ("model", RandomForestRegressor(n_estimators=240, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    baseline = np.repeat(float(y_train.mean()), len(y_test))
    metrics = {"mae": float(mean_absolute_error(y_test, pred)), "rmse": float(np.sqrt(mean_squared_error(y_test, pred))), "r2": float(r2_score(y_test, pred)), "baseline_mae": float(mean_absolute_error(y_test, baseline)), "baseline_rmse": float(np.sqrt(mean_squared_error(y_test, baseline))), "train_rows": len(X_train), "test_rows": len(X_test), "trained_at": datetime.now(timezone.utc).isoformat(), "model_version": "rf-regressor-v2", "data_label": "Synthetic demonstration data"}
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    medians={key:float(X_train[key].median()) for key in FEATURES}
    joblib.dump({"pipeline": pipe, "features": FEATURES, "metrics": metrics, "reference_values":medians}, model_path)
    return metrics

def load_model(model_path): return joblib.load(model_path)

def predict(model_bundle, values):
    cleaned = clean_frame(pd.DataFrame([values]))
    if cleaned[FEATURES].isna().all(axis=1).iloc[0]: raise ValueError("Enter at least one valid assessment score.")
    values = cleaned[FEATURES]
    return float(np.clip(model_bundle["pipeline"].predict(values)[0], 0, 100))

def feature_importance(bundle):
    model = bundle["pipeline"].named_steps["model"]
    return sorted(zip(bundle["features"], model.feature_importances_.tolist()), key=lambda item:item[1], reverse=True)

def local_sensitivity(bundle, values):
    """One-feature-at-a-time change from the training median; descriptive, not causal."""
    reference=bundle.get("reference_values")
    if not reference: return []
    baseline=dict(reference)
    estimate=predict(bundle,values)
    result=[]
    for feature in bundle["features"]:
        changed=dict(values); changed[feature]=reference[feature]
        delta=predict(bundle,changed)-estimate
        result.append({"feature":feature,"value":float(values[feature]),"reference":reference[feature],"delta_to_reference":round(delta,2)})
    return sorted(result,key=lambda item:abs(item["delta_to_reference"]),reverse=True)

def learning_path(score, thresholds=None):
    t = thresholds or DEFAULT_THRESHOLDS
    if score < t["remedial"]: path, why = "Remedial", "The estimated score is below the configured foundational threshold."
    elif score < t["standard"]: path, why = "Standard", "The estimate is within the configured core learning range."
    elif score < t["advanced"]: path, why = "Advanced", "The estimate meets the configured advanced threshold."
    else: path, why = "Enrichment", "The estimate meets the configured enrichment threshold."
    return path, why + " This is a reviewable recommendation, not a judgment of ability."
