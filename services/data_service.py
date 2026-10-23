import pandas as pd
from config import FEATURES
from services.prediction_service import clean_frame

def parse_column_mapping(raw):
    """Parse `cla1:Midterm I, cla2:Midterm II` user mapping into canonical-to-source names."""
    mapping={}
    for item in (raw or "").split(","):
        if ":" not in item: continue
        target,source=item.split(":",1)
        if target.strip(): mapping[target.strip()]=source.strip()
    return mapping

def read_upload(file_storage, column_mapping=None):
    name = (file_storage.filename or "").lower()
    if name.endswith(".csv"): frame = pd.read_csv(file_storage)
    elif name.endswith((".xlsx", ".xls")): frame = pd.read_excel(file_storage)
    else: raise ValueError("Use a CSV or Excel (.xlsx, .xls) file.")
    if frame.empty: raise ValueError("The uploaded file has no data rows.")
    original = len(frame)
    frame = clean_frame(frame, column_mapping=column_mapping, allow_missing_features=True)
    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates()
    missing = {c:int(frame[c].isna().sum()) for c in frame.columns if frame[c].isna().any()}
    usable=frame[FEATURES].notna().any(axis=1)
    valid=frame.loc[usable].copy()
    invalid_rows=int((~usable).sum())
    corrected_rows=int(valid[FEATURES].isna().any(axis=1).sum())
    return valid, {"input_rows":original, "valid_rows":len(valid), "duplicate_rows":duplicates, "invalid_rows":invalid_rows, "rejected_rows":duplicates+invalid_rows, "corrected_rows":corrected_rows, "missing_values":missing}
