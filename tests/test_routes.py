import io
import json
import re
import sqlite3
import pandas as pd
import pytest
import app as application
from database.db import init_db
from services.curriculum_service import generate_plan

@pytest.fixture
def client(tmp_path,monkeypatch):
    db_path=str(tmp_path/"test.sqlite")
    init_db(db_path)
    application.app.config.update(TESTING=True,DATABASE_PATH=db_path)
    monkeypatch.setattr(application,"MODEL",application.load_model(application.MODEL_PATH))
    return application.app.test_client()

def test_main_routes(client):
    for path in ["/","/dashboard","/students","/upload","/predict","/batch","/curriculum","/quizzes","/analytics","/reports","/about","/model-report","/api/health"]:
        assert client.get(path).status_code==200, path

def test_student_prediction_export(client):
    assert client.post("/students",data={"name":"Ada","subject":"Math"}).status_code==302
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn: sid=conn.execute("SELECT id FROM students WHERE name='Ada'").fetchone()[0]
    assert client.post(f"/students/{sid}/edit",data={"name":"Ada Lovelace","subject":"Mathematics","email":"ada@example.edu"}).status_code==302
    assert b"Ada Lovelace" in client.get("/students").data
    assert client.post("/predict",data={"cla1":"70","cla2":"65","assignment":"80","attendance":"90","previous_score":"68","path_override":"Enrichment"}).status_code==200
    assert b"Prediction history" in client.get("/reports").data
    assert b"Enrichment" in client.get("/reports").data
    response=client.get("/reports/predictions.csv")
    assert response.status_code==200 and b"predicted_score" in response.data

def test_curriculum_fallback(client,monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY",raising=False)
    response=client.post("/curriculum",data={"subject":"Math","topic":"Fractions","score":"40","path":"Remedial","hours":"3"})
    assert response.status_code==200 and b"Local template fallback" in response.data
    response=client.post("/quizzes",data={"subject":"Math","topic":"Fractions"})
    assert response.status_code==200 and b"Quiz" in response.data

def test_batch_upload_and_import(client):
    data=pd.DataFrame({"cla1":[60],"cla2":[70],"assignment":[75],"attendance":[90],"previous_score":[65]}).to_csv(index=False).encode()
    r=client.post("/batch",data={"dataset":(io.BytesIO(data),"scores.csv")},content_type="multipart/form-data")
    assert r.status_code==200 and b"1 score estimates" in r.data
    payload=json.dumps([{"student_name":"Learner A","cla1":60,"cla2":70,"assignment":75,"attendance":90,"previous_score":65}])
    assert client.post("/upload/import",data={"rows":payload}).status_code==302
    partial=json.dumps([{"student_name":"Learner B","cla1":60,"cla2":None,"assignment":None,"attendance":None,"previous_score":None}])
    assert client.post("/upload/import",data={"rows":partial}).status_code==302
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn:
        raw=conn.execute("SELECT cla1,cla2,imputed_features FROM assessments ORDER BY id DESC LIMIT 1").fetchone()
    assert raw[0]==60 and raw[1] is None and "cla2" in raw[2]
    assert client.get("/batch/export.csv").status_code==200

def test_sample_and_upload_preview(client):
    assert client.get("/sample.csv").status_code==200
    data=pd.DataFrame({"cla1":[60],"cla2":[70],"assignment":[75],"attendance":[90],"previous_score":[65]}).to_csv(index=False).encode()
    response=client.post("/upload",data={"dataset":(io.BytesIO(data),"scores.csv")},content_type="multipart/form-data")
    assert response.status_code==200 and b"1 accepted" in response.data
    token=re.search(rb'name="import_token" value="([^"]+)"',response.data).group(1).decode()
    assert client.post("/upload/import",data={"import_token":token}).status_code==302
    assert client.get("/sample.xlsx").status_code==200

def test_curriculum_review_progress_and_profile(client):
    response=client.post("/students",data={"name":"Learner","subject":"CS"})
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn: sid=conn.execute("SELECT id FROM students WHERE name='Learner'").fetchone()[0]
    generated=client.post("/curriculum",data={"student_id":str(sid),"subject":"CS","topic":"Trees","score":"72","path":"Advanced","hours":"3","sessions":"2","level":"Undergraduate","objectives":"Traverse a tree"})
    assert generated.status_code==200 and b"Local template fallback" in generated.data
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn: plan_id=conn.execute("SELECT id FROM plans ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert b"ORDERED LEARNING PATHWAY" in client.get(f"/curriculum/{plan_id}").data
    assert client.post(f"/curriculum/{plan_id}/modules/0/complete").status_code==302
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn:
        original=conn.execute("SELECT original_content FROM plans WHERE id=?",(plan_id,)).fetchone()[0]
    plan=json.loads(original); plan["title"]="Edited title"
    assert client.post(f"/curriculum/{plan_id}/edit",data={"structured_json":json.dumps(plan)}).status_code==302
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn:
        saved=conn.execute("SELECT original_content,edited_content FROM plans WHERE id=?",(plan_id,)).fetchone()
    assert saved[0]==original and json.loads(saved[1])["title"]=="Edited title"
    assert client.post(f"/curriculum/{plan_id}/approve").status_code==302
    assert client.get(f"/students/{sid}").status_code==200

def test_quiz_take_and_score(client):
    assert client.post("/quizzes",data={"subject":"CS","topic":"Trees","count":"3"}).status_code==200
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn: quiz_id=conn.execute("SELECT id FROM quizzes ORDER BY id DESC LIMIT 1").fetchone()[0]
    page=client.get(f"/quizzes/{quiz_id}")
    assert page.status_code==200 and b"Answer the questions" in page.data and b"Edit quiz" in page.data
    assert client.get(f"/quizzes/{quiz_id}/edit").status_code==200
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn:
        original=conn.execute("SELECT original_questions_json FROM quizzes WHERE id=?",(quiz_id,)).fetchone()[0]
    edited=json.loads(original); edited["title"]="Educator edited title"
    assert client.post(f"/quizzes/{quiz_id}/edit",data={"questions_json":json.dumps(edited)}).status_code==302
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn:
        saved=conn.execute("SELECT original_questions_json,edited_questions_json,status FROM quizzes WHERE id=?",(quiz_id,)).fetchone()
    assert saved[0]==original and json.loads(saved[1])["title"]=="Educator edited title" and saved[2]=="edited"
    assert b"Educator edited title" in client.get(f"/quizzes/{quiz_id}").data
    response=client.post(f"/quizzes/{quiz_id}",data={"1":"0","2":"0","3":"0"})
    assert response.status_code==200 and b"ATTEMPT RESULT" in response.data
    assert client.get(f"/quizzes/{quiz_id}/export.csv").status_code==200

def test_csrf_required_outside_test_mode(client):
    application.app.config["TESTING"]=False
    try:
        client.get("/students")
        assert client.post("/students",data={"name":"Blocked","subject":"CS"}).status_code==400
        with client.session_transaction() as sess: token=sess["csrf_token"]
        assert client.post("/students",data={"_csrf_token":token,"name":"Allowed","subject":"CS"}).status_code==302
    finally: application.app.config["TESTING"]=True

def test_student_delete(client):
    client.post("/students",data={"name":"Temporary","subject":"CS"})
    with sqlite3.connect(application.app.config["DATABASE_PATH"]) as conn: sid=conn.execute("SELECT id FROM students WHERE name='Temporary'").fetchone()[0]
    assert client.post(f"/students/{sid}/delete").status_code==302
    assert f"/students/{sid}" not in client.get("/students").data.decode()
