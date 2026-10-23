import pandas as pd
import pytest
from config import MODEL_PATH, SAMPLE_DATA_PATH
from generate_dataset import generate
from services.prediction_service import clean_frame, learning_path, load_model, local_sensitivity, predict, train_model

def test_train_save_load_predict(tmp_path):
    csv=tmp_path/"sample.csv"; model=tmp_path/"model.joblib"
    generate(csv, rows=40)
    metrics=train_model(csv,model)
    bundle=load_model(model)
    assert metrics["train_rows"]+metrics["test_rows"] == 40
    assert 0 <= predict(bundle,dict(cla1=70,cla2=72,assignment=80,attendance=90,previous_score=65)) <= 100
    assert metrics["baseline_mae"] >= 0 and metrics["rmse"] >= 0
    assert len(local_sensitivity(bundle,dict(cla1=70,cla2=72,assignment=80,attendance=90,previous_score=65)))==5
    assert 0 <= predict(bundle,{"cla1":70,"cla2":None,"assignment":None,"attendance":85,"previous_score":None}) <= 100

def test_invalid_and_missing():
    with pytest.raises(ValueError): clean_frame(pd.DataFrame({"cla1":[2]}))
    bundle=load_model(MODEL_PATH)
    with pytest.raises(ValueError): predict(bundle,dict(cla1=None,cla2=None,assignment=None,attendance=None,previous_score=None))
    with pytest.raises(ValueError): clean_frame(pd.DataFrame({"cla1":[1],"cla2":[1],"assignment":[1],"attendance":[1],"previous_score":[1]}),True)

def test_learning_paths():
    assert learning_path(42)[0] == "Remedial"
    assert learning_path(60)[0] == "Standard"
    assert learning_path(77)[0] == "Advanced"
    assert learning_path(90)[0] == "Enrichment"

def test_sample_dataset_exists():
    assert SAMPLE_DATA_PATH.exists()
