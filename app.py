"""EduNexa AI local academic demonstration application."""
import csv
import io
import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, Response, abort, flash, redirect, render_template, request, send_file, session, url_for
from markupsafe import Markup, escape
import re

from config import BASE_DIR, DATABASE_PATH, MODEL_PATH, SAMPLE_DATA_PATH, MAX_CONTENT_LENGTH, ALLOWED_EXTENSIONS, FEATURES
from database.db import connect, init_db
from generate_dataset import generate
from services.curriculum_service import generate_curriculum, generate_quiz, score_quiz, validate_curriculum, validate_quiz
from services.data_service import read_upload, parse_column_mapping
from services.prediction_service import feature_importance, learning_path, load_model, local_sensitivity, predict, train_model

load_dotenv(BASE_DIR / ".env")
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-demo-change-this-key")
app.config.update(MAX_CONTENT_LENGTH=MAX_CONTENT_LENGTH, DATABASE_PATH=DATABASE_PATH)
UPLOAD_PREVIEWS = {}

def ensure_model():
    if not SAMPLE_DATA_PATH.exists(): generate()
    if not Path(MODEL_PATH).exists(): train_model(SAMPLE_DATA_PATH, MODEL_PATH)
    return load_model(MODEL_PATH)

init_db(app.config["DATABASE_PATH"])
try:
    MODEL = ensure_model()
    MODEL_ERROR = None
except Exception as exc:
    MODEL = None
    MODEL_ERROR = str(exc)
if MODEL:
    with connect(app.config["DATABASE_PATH"]) as conn:
        current = conn.execute("SELECT id FROM model_evaluations WHERE model_version=?", (MODEL["metrics"].get("model_version", "rf-v1"),)).fetchone()
        if not current:
            conn.execute("INSERT INTO model_evaluations(model_version,metrics_json,trained_at) VALUES(?,?,?)", (MODEL["metrics"].get("model_version", "rf-v1"), json.dumps(MODEL["metrics"]), MODEL["metrics"].get("trained_at", datetime.now(timezone.utc).isoformat())))

def db(): return connect(app.config["DATABASE_PATH"])

def parse_curriculum_content(raw, subject, topic):
    try:
        return validate_curriculum(json.loads(raw))
    except (ValueError,TypeError,json.JSONDecodeError):
        # Keep readable drafts from the earlier prototype accessible after the upgrade.
        body=str(raw).strip()[:10000] or "Legacy curriculum draft; review and edit before use."
        return validate_curriculum({"title":f"{topic}: saved curriculum draft","subject":subject,"target_level":"Unspecified","topic":topic,"learner_assumptions":["Legacy curriculum content; original wording retained for review."],"learning_objectives":[f"Review the saved learning material for {topic} and define measurable objectives."],"prerequisites":["Educator to confirm prerequisites."],"modules":[{"title":"Saved draft review","duration_minutes":45,"lesson":body,"activities":["Review and edit the original draft.","Confirm subject-specific accuracy before assigning."],"checkpoint":"Educator confirms the lesson and checkpoint align with the intended objectives."}],"mastery_criteria":["Educator defines and reviews mastery evidence for this lesson."],"follow_up":["Edit and approve this migrated draft before learner use."]})

def csrf_token():
    token=session.get("csrf_token")
    if not token:
        token=secrets.token_urlsafe(32)
        session["csrf_token"]=token
    return token

app.jinja_env.globals["csrf_token"] = csrf_token

@app.before_request
def protect_state_changes():
    if request.method == "POST" and not app.testing:
        expected=session.get("csrf_token", "")
        supplied=request.form.get("_csrf_token", "")
        if not expected or not secrets.compare_digest(expected, supplied): abort(400, "Your form expired. Refresh the page and try again.")

@app.context_processor
def shared_context():
    return {"model_ready":MODEL is not None, "demo_data":True}

@app.template_filter("markdown_safe")
def markdown_safe(value):
    text=escape(str(value))
    text=re.sub(r"^### (.+)$",r"<h3>\1</h3>",text,flags=re.M)
    text=re.sub(r"^## (.+)$",r"<h2>\1</h2>",text,flags=re.M)
    text=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",text)
    lines=[]; in_list=False
    for line in text.splitlines():
        if line.startswith("- "):
            if not in_list: lines.append("<ul>"); in_list=True
            lines.append("<li>"+line[2:]+"</li>")
        else:
            if in_list: lines.append("</ul>"); in_list=False
            if line.startswith(("<h2>","<h3>")): lines.append(line)
            elif line.strip(): lines.append("<p>"+line+"</p>")
    if in_list: lines.append("</ul>")
    return Markup("\n".join(lines))

@app.errorhandler(400)
def bad_request(error):
    return render_template("error.html", code=400, message=getattr(error,"description","The request could not be processed.")),400

@app.errorhandler(409)
def conflict(error):
    return render_template("error.html",code=409,message=getattr(error,"description","The requested state change is not available yet.")),409

@app.errorhandler(413)
def too_large(_):
    flash("The file exceeds the 8 MB upload limit.","error")
    return redirect(url_for("upload"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    with db() as c:
        student_count=c.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        assessment_count=c.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        observed_avg=c.execute("SELECT AVG(final_score) FROM assessments WHERE final_score IS NOT NULL").fetchone()[0]
        preds=c.execute("SELECT p.predicted_score,p.path,p.created_at,s.name FROM predictions p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC LIMIT 6").fetchall()
        paths={r[0]:r[1] for r in c.execute("SELECT path,COUNT(*) FROM recommendations WHERE id IN (SELECT MAX(id) FROM recommendations GROUP BY student_id) GROUP BY path")}
        recent=c.execute("SELECT a.created_at,a.final_score,a.subject,a.topic,a.student_id,s.name FROM assessments a LEFT JOIN students s ON s.id=a.student_id ORDER BY a.id DESC LIMIT 6").fetchall()
        plans=c.execute("SELECT id,subject,topic,status,mode,created_at FROM plans ORDER BY id DESC LIMIT 4").fetchall()
        bands=[r[0] for r in c.execute("SELECT final_score FROM assessments WHERE final_score IS NOT NULL")]
        review_count=c.execute("SELECT COUNT(*) FROM recommendations WHERE path='Remedial' AND id IN (SELECT MAX(id) FROM recommendations GROUP BY student_id)").fetchone()[0]
    metrics=MODEL["metrics"] if MODEL else {}
    return render_template("dashboard.html",students=student_count,assessment_count=assessment_count,observed_avg=round(observed_avg,1) if observed_avg is not None else None,predictions=preds,distribution=paths,recent=recent,plans=plans,review_count=review_count,metrics=metrics,bands=bands)

@app.route("/students",methods=["GET","POST"])
def students():
    if request.method=="POST":
        name=request.form.get("name","").strip(); subject=request.form.get("subject","Computer Science").strip()
        if not name or len(name)>100 or len(subject)>80: flash("Enter a learner name (up to 100 characters) and subject.","error")
        else:
            try:
                with db() as c: c.execute("INSERT INTO students(name,subject) VALUES(?,?)",(name,subject))
                flash("Learner profile created.","success")
            except Exception as exc: flash("Could not create the profile: "+str(exc),"error")
        return redirect(url_for("students"))
    q=request.args.get("q","").strip()[:100]; page=max(1,request.args.get("page",1,type=int)); limit=20; offset=(page-1)*limit
    with db() as c:
        total=c.execute("SELECT COUNT(*) FROM students WHERE name LIKE ? OR subject LIKE ?",(f"%{q}%",f"%{q}%")).fetchone()[0]
        rows=c.execute("SELECT s.*,(SELECT p.predicted_score FROM predictions p WHERE p.student_id=s.id ORDER BY p.id DESC LIMIT 1) latest_score,(SELECT p.path FROM predictions p WHERE p.student_id=s.id ORDER BY p.id DESC LIMIT 1) latest_path,(SELECT p.created_at FROM predictions p WHERE p.student_id=s.id ORDER BY p.id DESC LIMIT 1) prediction_at,(SELECT final_score FROM assessments a WHERE a.student_id=s.id AND a.final_score IS NOT NULL ORDER BY id DESC LIMIT 1) observed_score FROM students s WHERE name LIKE ? OR subject LIKE ? ORDER BY s.id DESC LIMIT ? OFFSET ?",(f"%{q}%",f"%{q}%",limit,offset)).fetchall()
    return render_template("students.html",students=rows,q=q,page=page,pages=max(1,(total+limit-1)//limit),total=total)

@app.route("/students/<int:sid>")
def student_profile(sid):
    with db() as c:
        student=c.execute("SELECT * FROM students WHERE id=?",(sid,)).fetchone()
        if not student: abort(404)
        assessments=c.execute("SELECT * FROM assessments WHERE student_id=? ORDER BY id",(sid,)).fetchall()
        predictions=c.execute("SELECT * FROM predictions WHERE student_id=? ORDER BY id DESC",(sid,)).fetchall()
        plans=c.execute("SELECT * FROM plans WHERE student_id=? ORDER BY id DESC",(sid,)).fetchall()
        recs=c.execute("SELECT * FROM recommendations WHERE student_id=? ORDER BY id DESC",(sid,)).fetchall()
        attempts=c.execute("SELECT qa.*,q.title FROM quiz_attempts qa JOIN quizzes q ON q.id=qa.quiz_id WHERE qa.student_id=? ORDER BY qa.id DESC",(sid,)).fetchall()
        topic_stats=c.execute("SELECT subject,topic,COUNT(*) sample_count,AVG(final_score) observed_avg,MIN(final_score) low,MAX(final_score) high FROM assessments WHERE student_id=? AND topic IS NOT NULL AND topic!='' AND final_score IS NOT NULL GROUP BY subject,topic ORDER BY sample_count DESC",(sid,)).fetchall()
    observed=[a["final_score"] for a in assessments if a["final_score"] is not None]
    delta=round(observed[-1]-observed[-2],1) if len(observed)>1 else None
    return render_template("student_profile.html",student=student,assessments=assessments,predictions=predictions,plans=plans,recommendations=recs,attempts=attempts,score_change=delta,topic_stats=topic_stats)

@app.route("/students/<int:sid>/edit",methods=["POST"])
def edit_student(sid):
    name=request.form.get("name","").strip(); subject=request.form.get("subject","").strip()
    if not name or len(name)>100 or not subject or len(subject)>80: flash("Check the learner name and subject.","error")
    else:
        with db() as c: c.execute("UPDATE students SET name=?,subject=? WHERE id=?",(name,subject,sid))
        flash("Learner profile updated.","success")
    return redirect(url_for("student_profile",sid=sid))

@app.route("/students/<int:sid>/delete",methods=["POST"])
def delete_student(sid):
    with db() as c: c.execute("DELETE FROM students WHERE id=?",(sid,))
    flash("Learner profile deleted. Related assessment records remain anonymized.","success")
    return redirect(url_for("students"))

def record_recommendation(conn, student_id, assessment_id, score, evidence):
    path,reason=learning_path(float(score))
    conn.execute("INSERT INTO recommendations(student_id,assessment_id,path,rationale,evidence_type) VALUES(?,?,?,?,?)",(student_id,assessment_id,path,reason,evidence))
    return path,reason

@app.route("/students/<int:sid>/assessments",methods=["POST"])
def add_assessment(sid):
    with db() as c:
        student=c.execute("SELECT * FROM students WHERE id=?",(sid,)).fetchone()
        if not student: abort(404)
    try:
        values={key:float(request.form.get(key,"")) for key in FEATURES}
        observed=float(request.form.get("final_score",""))
        if any(not 0<=x<=100 for x in [*values.values(),observed]): raise ValueError("Every score must be between 0 and 100.")
        subject=request.form.get("subject",student["subject"]).strip()[:80]; topic=request.form.get("topic","").strip()[:120]
        with db() as c:
            cur=c.execute("INSERT INTO assessments(student_id,cla1,cla2,assignment,attendance,previous_score,final_score,subject,topic,assessment_date) VALUES(?,?,?,?,?,?,?,?,?,?)",(sid,*[values[k] for k in FEATURES],observed,subject,topic,request.form.get("assessment_date") or None))
            path,reason=record_recommendation(c,sid,cur.lastrowid,observed,"observed assessment score")
            if MODEL:
                estimate=predict(MODEL,values)
                model_path,model_reason=learning_path(estimate)
                c.execute("INSERT INTO predictions(student_id,assessment_id,predicted_score,path,explanation) VALUES(?,?,?,?,?)",(sid,cur.lastrowid,estimate,model_path,model_reason))
        flash(f"Observed assessment recorded. Current pathway recommendation: {path}.","success")
    except Exception as exc: flash("Assessment was not saved: "+str(exc),"error")
    return redirect(url_for("student_profile",sid=sid))

@app.route("/upload",methods=["GET","POST"])
def upload():
    result=None
    if request.method=="POST":
        file=request.files.get("dataset")
        if not file or not file.filename: flash("Choose a CSV or Excel file.","error")
        elif Path(file.filename).suffix.lower().lstrip(".") not in ALLOWED_EXTENSIONS: flash("Unsupported format. Choose CSV, XLSX, or XLS.","error")
        else:
            try:
                frame,stats=read_upload(file,parse_column_mapping(request.form.get("mapping")))
                if frame.empty: raise ValueError("No valid rows were found for the required prediction features.")
                now=time.time()
                for old_token,(created_at,_) in list(UPLOAD_PREVIEWS.items()):
                    if now-created_at>=900: UPLOAD_PREVIEWS.pop(old_token,None)
                if len(UPLOAD_PREVIEWS)>=50: raise ValueError("Too many active previews. Wait for older previews to expire and retry.")
                token=secrets.token_urlsafe(24)
                UPLOAD_PREVIEWS[token]=(now,frame.to_dict(orient="records"))
                result={"stats":stats,"preview":frame.head(12).to_dict(orient="records"),"token":token}
                flash(f"Validated {stats['valid_rows']} rows. Review counts and preview before importing.","success")
            except Exception as exc: flash("Could not validate upload: "+str(exc),"error")
    return render_template("upload.html",result=result)

@app.route("/upload/import",methods=["POST"])
def import_rows():
    try:
        token=request.form.get("import_token","")
        preview=UPLOAD_PREVIEWS.pop(token,None) if token else None
        if preview and time.time()-preview[0]<900: rows=preview[1]
        elif app.testing and request.form.get("rows"): rows=json.loads(request.form["rows"])
        else: raise ValueError("The preview expired. Upload and validate the file again.")
        if not isinstance(rows,list) or not rows or len(rows)>10000: raise ValueError("Choose 1–10,000 valid rows to import.")
        frame=pd.DataFrame(rows)
        if any(key not in frame for key in FEATURES): raise ValueError("Required feature values are missing.")
        frame[FEATURES]=frame[FEATURES].apply(pd.to_numeric,errors="coerce")
        if not frame[FEATURES].notna().any(axis=1).all() or ((frame[FEATURES]<0)|(frame[FEATURES]>100)).any().any(): raise ValueError("Each row needs at least one usable feature; numeric values must be between 0 and 100.")
        with db() as c:
            for row in rows:
                name=str(row.get("student_name", "Imported learner")).strip()[:100] or "Imported learner"
                subject=str(row.get("subject", "Computer Science"))[:80]
                student_id=row.get("student_id")
                if student_id and not c.execute("SELECT id FROM students WHERE id=?",(student_id,)).fetchone(): student_id=None
                if not student_id:
                    cur=c.execute("INSERT INTO students(name,subject) VALUES(?,?)",(name,subject)); student_id=cur.lastrowid
                score=row.get("final_score")
                source={k:(None if pd.isna(row.get(k)) else float(row[k])) for k in FEATURES}; imputed=[k for k,v in source.items() if v is None]
                cur=c.execute("INSERT INTO assessments(student_id,cla1,cla2,assignment,attendance,previous_score,final_score,subject,topic,assessment_values_json,imputed_features) VALUES(?,?,?,?,?,?,?,?,?,?,?)",(student_id,*[source[k] for k in FEATURES],score,subject,row.get("topic"),json.dumps(source),json.dumps(imputed)))
                if score is not None and not pd.isna(score): record_recommendation(c,student_id,cur.lastrowid,float(score),"observed assessment score")
        flash(f"Imported {len(rows)} accepted records. Rejected and duplicate rows were reported in the preview.","success")
    except Exception as exc: flash("Import failed: "+str(exc),"error")
    return redirect(url_for("students"))

@app.route("/sample.csv")
def sample_csv(): return send_file(SAMPLE_DATA_PATH,as_attachment=True,download_name="edunexa_synthetic_sample.csv",mimetype="text/csv")

@app.route("/sample.xlsx")
def sample_xlsx(): return send_file(BASE_DIR/"data"/"sample_students.xlsx",as_attachment=True,download_name="edunexa_synthetic_sample.xlsx")

@app.route("/predict",methods=["GET","POST"])
def predict_page():
    result=None
    with db() as c: student_rows=c.execute("SELECT id,name,subject FROM students ORDER BY name").fetchall()
    if request.method=="POST":
        if not MODEL: flash("Prediction model unavailable. Run `python train_model.py` and reload.","error")
        else:
            try:
                values={key:float(request.form.get(key,"")) for key in FEATURES}
                if any(not 0<=x<=100 for x in values.values()): raise ValueError("Assessment values must be between 0 and 100.")
                estimate=predict(MODEL,values); suggested,reason=learning_path(estimate)
                override=request.form.get("path_override","").strip()
                path=override if override in {"Remedial","Standard","Advanced","Enrichment"} else suggested
                if path!=suggested: reason=f"Educator override: model suggested {suggested}; educator selected {path}. Review this recommendation."
                sid=request.form.get("student_id") or None
                with db() as c:
                    assessment=c.execute("INSERT INTO assessments(student_id,cla1,cla2,assignment,attendance,previous_score,subject,topic) VALUES(?,?,?,?,?,?,?,?)",(sid,*[values[k] for k in FEATURES],request.form.get("subject","Computer Science")[:80],request.form.get("topic","")[:120]))
                    c.execute("INSERT INTO predictions(student_id,assessment_id,predicted_score,path,explanation) VALUES(?,?,?,?,?)",(sid,assessment.lastrowid,estimate,path,reason))
                    c.execute("INSERT INTO recommendations(student_id,assessment_id,path,rationale,evidence_type) VALUES(?,?,?,?,?)",(sid,assessment.lastrowid,path,reason,"model prediction; educator review"))
                result={"score":round(estimate,1),"path":path,"reason":reason,"suggested":suggested,"values":values,"sensitivity":local_sensitivity(MODEL,values)}
            except Exception as exc: flash("Prediction could not be created: "+str(exc),"error")
    return render_template("predict.html",features=FEATURES,students=student_rows,result=result,metrics=MODEL["metrics"] if MODEL else {},importance=feature_importance(MODEL) if MODEL else [],model_error=MODEL_ERROR)

@app.route("/batch",methods=["GET","POST"])
def batch():
    results=None; stats=None
    if request.method=="POST":
        try:
            file=request.files.get("dataset")
            if not file or Path(file.filename).suffix.lower().lstrip(".") not in ALLOWED_EXTENSIONS: raise ValueError("Choose a CSV or Excel file.")
            frame,stats=read_upload(file,parse_column_mapping(request.form.get("mapping")))
            if not MODEL: raise ValueError("Model unavailable; run `python train_model.py` first.")
            scores=MODEL["pipeline"].predict(frame[FEATURES]); results=[]
            with db() as c:
                job=c.execute("INSERT INTO batch_jobs(input_rows,valid_rows,rejected_rows) VALUES(?,?,?)",(stats["input_rows"],stats["valid_rows"],stats["rejected_rows"]))
                batch_id=job.lastrowid
                for index,(_,row) in enumerate(frame.iterrows()):
                    estimate=float(scores[index]); path,why=learning_path(estimate)
                    name=str(row.get("student_name",f"Batch learner {index+1}"))[:100]
                    cur=c.execute("INSERT INTO students(name,subject) VALUES(?,?)",(name,str(row.get("subject","Computer Science"))[:80])); sid=cur.lastrowid
                    source={k:(None if pd.isna(row[k]) else float(row[k])) for k in FEATURES}; imputed=[k for k,v in source.items() if v is None]
                    assessment=c.execute("INSERT INTO assessments(student_id,cla1,cla2,assignment,attendance,previous_score,final_score,subject,topic,assessment_values_json,imputed_features) VALUES(?,?,?,?,?,?,?,?,?,?,?)",(sid,*[source[k] for k in FEATURES],row.get("final_score"),str(row.get("subject","Computer Science"))[:80],row.get("topic"),json.dumps(source),json.dumps(imputed)))
                    pred=c.execute("INSERT INTO predictions(student_id,assessment_id,batch_id,predicted_score,path,explanation) VALUES(?,?,?,?,?,?)",(sid,assessment.lastrowid,batch_id,estimate,path,why))
                    c.execute("INSERT INTO recommendations(student_id,assessment_id,path,rationale,evidence_type) VALUES(?,?,?,?,?)",(sid,assessment.lastrowid,path,why,"batch model prediction; educator review"))
                    results.append({"id":pred.lastrowid,"row":index+1,"name":name,"score":round(estimate,1),"path":path})
            flash(f"Created {len(results)} estimates from {stats['valid_rows']} valid rows.","success")
        except Exception as exc: flash("Batch prediction failed: "+str(exc),"error")
    return render_template("batch.html",results=results,stats=stats)

@app.route("/batch/export.csv")
def export_batch():
    with db() as c:
        job_id=request.args.get("job_id",type=int)
        if not job_id: 
            latest=c.execute("SELECT id FROM batch_jobs ORDER BY id DESC LIMIT 1").fetchone()
            job_id=latest["id"] if latest else None
        rows=c.execute("SELECT s.name,p.predicted_score,p.path,p.explanation,p.created_at FROM predictions p LEFT JOIN students s ON s.id=p.student_id WHERE p.batch_id=? ORDER BY p.id",(job_id,)).fetchall() if job_id else []
    return csv_response("edunexa_predictions.csv",["learner","predicted_score","learning_path","explanation","created_at"],rows)

def curriculum_form_values(form):
    return {"subject":form.get("subject","Computer Science").strip()[:100],"topic":form.get("topic","").strip()[:160],"score":float(form.get("score",60)),"path":form.get("path","Standard"),"hours":int(form.get("hours",4)),"level":form.get("level","Undergraduate"),"objectives":[x.strip() for x in form.get("objectives","").splitlines() if x.strip()],"prerequisites":[x.strip() for x in form.get("prerequisites","").splitlines() if x.strip()],"difficulty":form.get("difficulty","Intermediate"),"sessions":int(form.get("sessions",3)),"learning_format":form.get("learning_format","Mixed")}

@app.route("/curriculum",methods=["GET","POST"])
def curriculum():
    result=None
    with db() as c:
        students=c.execute("SELECT id,name,subject FROM students ORDER BY name").fetchall()
        saved=c.execute("SELECT p.*,s.name student_name FROM plans p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC LIMIT 12").fetchall()
    if request.method=="POST":
        try:
            values=curriculum_form_values(request.form)
            if not values["topic"]: raise ValueError("Enter a topic.")
            if not 0<=values["score"]<=100 or not 1<=values["hours"]<=40 or not 1<=values["sessions"]<=14: raise ValueError("Check score, hours, and session count.")
            student_id=request.form.get("student_id") or None
            evidence=None
            with db() as c:
                if student_id:
                    student=c.execute("SELECT id FROM students WHERE id=?",(student_id,)).fetchone()
                    if not student: raise ValueError("Selected learner profile does not exist.")
                    observed=c.execute("SELECT final_score,subject,topic,created_at FROM assessments WHERE student_id=? AND final_score IS NOT NULL ORDER BY id DESC LIMIT 1",(student_id,)).fetchone()
                    prediction=c.execute("SELECT predicted_score,created_at FROM predictions WHERE student_id=? ORDER BY id DESC LIMIT 1",(student_id,)).fetchone()
                    if observed:
                        values["score"]=float(observed["final_score"])
                        evidence=f"Most recent observed assessment score {observed['final_score']}/100 on {observed['created_at']} (subject/topic: {observed['subject']} / {observed['topic'] or 'not recorded'})."
                    elif prediction:
                        values["score"]=float(prediction["predicted_score"])
                        evidence=f"Model-predicted score {prediction['predicted_score']}/100 on {prediction['created_at']}; this is an estimate, not an observed result."
                result,mode=generate_curriculum(values["subject"],values["topic"],values["score"],values["path"],values["hours"],level=values["level"],objectives=values["objectives"],prerequisites=values["prerequisites"],difficulty=values["difficulty"],sessions=values["sessions"],learning_format=values["learning_format"],evidence=evidence)
                cur=c.execute("INSERT INTO plans(student_id,subject,topic,content,mode,original_content,structured_json,status) VALUES(?,?,?,?,?,?,?,?)",(student_id,values["subject"],values["topic"],json.dumps(result),mode,json.dumps(result),json.dumps(result),"draft"))
                for index,module in enumerate(result["modules"]):
                    c.execute("INSERT INTO curriculum_modules(plan_id,module_index,title,duration_minutes,status) VALUES(?,?,?,?,?)",(cur.lastrowid,index,module["title"],module["duration_minutes"],"current" if index==0 else "upcoming"))
            result={"id":cur.lastrowid,"data":result,"mode":mode,"status":"draft"}
            flash("Curriculum draft saved. Review, edit, and approve it before use.","success")
        except Exception as exc: flash("Could not generate curriculum: "+str(exc),"error")
    return render_template("curriculum.html",students=students,saved=saved,result=result)

@app.route("/curriculum/<int:plan_id>")
def curriculum_view(plan_id):
    with db() as c:
        plan=c.execute("SELECT p.*,s.name student_name FROM plans p LEFT JOIN students s ON s.id=p.student_id WHERE p.id=?",(plan_id,)).fetchone()
        progress=c.execute("SELECT * FROM curriculum_modules WHERE plan_id=? ORDER BY module_index",(plan_id,)).fetchall()
    if not plan: abort(404)
    raw=plan["edited_content"] or plan["structured_json"] or plan["content"]
    data=parse_curriculum_content(raw,plan["subject"],plan["topic"])
    if not progress:
        with db() as c:
            for i,module in enumerate(data["modules"]): c.execute("INSERT OR IGNORE INTO curriculum_modules(plan_id,module_index,title,duration_minutes,status) VALUES(?,?,?,?,?)",(plan_id,i,module["title"],module["duration_minutes"],"current" if i==0 else "upcoming"))
            progress=c.execute("SELECT * FROM curriculum_modules WHERE plan_id=? ORDER BY module_index",(plan_id,)).fetchall()
    return render_template("curriculum_view.html",plan=plan,data=data,progress=progress)

@app.route("/curriculum/<int:plan_id>/modules/<int:module_index>/complete",methods=["POST"])
def curriculum_module_complete(plan_id,module_index):
    with db() as c:
        module=c.execute("SELECT * FROM curriculum_modules WHERE plan_id=? AND module_index=?",(plan_id,module_index)).fetchone()
        if not module: abort(404)
        if module["status"]=="upcoming": abort(409,"Complete the current learning module before advancing this pathway.")
        c.execute("UPDATE curriculum_modules SET status='completed',completed_at=CURRENT_TIMESTAMP WHERE id=?",(module["id"],))
        next_module=c.execute("SELECT * FROM curriculum_modules WHERE plan_id=? AND module_index>? AND status='upcoming' ORDER BY module_index LIMIT 1",(plan_id,module_index)).fetchone()
        if next_module: c.execute("UPDATE curriculum_modules SET status='current' WHERE id=?",(next_module["id"],))
    flash("Learning module marked complete. The next module is now current when available.","success")
    return redirect(url_for("curriculum_view",plan_id=plan_id))

@app.route("/curriculum/<int:plan_id>/edit",methods=["GET","POST"])
def curriculum_edit(plan_id):
    with db() as c: plan=c.execute("SELECT * FROM plans WHERE id=?",(plan_id,)).fetchone()
    if not plan: abort(404)
    raw=plan["edited_content"] or plan["structured_json"] or plan["content"]
    current=json.dumps(parse_curriculum_content(raw,plan["subject"],plan["topic"]),indent=2) if request.method=="GET" else request.form.get("structured_json",raw)
    if request.method=="POST":
        try:
            data=validate_curriculum(json.loads(request.form.get("structured_json","")))
            with db() as c:
                c.execute("UPDATE plans SET edited_content=?,structured_json=?,status='edited',updated_at=CURRENT_TIMESTAMP WHERE id=?",(json.dumps(data),json.dumps(data),plan_id))
                c.execute("DELETE FROM curriculum_modules WHERE plan_id=? AND module_index>=?",(plan_id,len(data["modules"])))
                for index,module in enumerate(data["modules"]):
                    existing=c.execute("SELECT id FROM curriculum_modules WHERE plan_id=? AND module_index=?",(plan_id,index)).fetchone()
                    if existing: c.execute("UPDATE curriculum_modules SET title=?,duration_minutes=? WHERE id=?",(module["title"],module["duration_minutes"],existing["id"]))
                    else: c.execute("INSERT INTO curriculum_modules(plan_id,module_index,title,duration_minutes,status) VALUES(?,?,?,?,?)",(plan_id,index,module["title"],module["duration_minutes"],"upcoming"))
            flash("Curriculum edits saved. The original generated draft is preserved.","success")
            return redirect(url_for("curriculum_view",plan_id=plan_id))
        except Exception as exc: flash("Curriculum changes were not saved: "+str(exc),"error"); current=request.form.get("structured_json",current)
    return render_template("curriculum_edit.html",plan=plan,structured_json=current)

@app.route("/curriculum/<int:plan_id>/approve",methods=["POST"])
def curriculum_approve(plan_id):
    with db() as c:
        if not c.execute("SELECT id FROM plans WHERE id=?",(plan_id,)).fetchone(): abort(404)
        c.execute("UPDATE plans SET status='approved',updated_at=CURRENT_TIMESTAMP WHERE id=?",(plan_id,))
    flash("Curriculum marked educator-approved.","success"); return redirect(url_for("curriculum_view",plan_id=plan_id))

@app.route("/curriculum/<int:plan_id>/duplicate",methods=["POST"])
def curriculum_duplicate(plan_id):
    with db() as c:
        row=c.execute("SELECT * FROM plans WHERE id=?",(plan_id,)).fetchone()
        if not row: abort(404)
        cur=c.execute("INSERT INTO plans(student_id,subject,topic,content,mode,original_content,structured_json,status) VALUES(?,?,?,?,?,?,?,?)",(row["student_id"],row["subject"],row["topic"],row["content"],row["mode"],row["content"],row["edited_content"] or row["structured_json"],"draft"))
        structured=parse_curriculum_content(row["edited_content"] or row["structured_json"] or row["content"],row["subject"],row["topic"])
        for index,module in enumerate(structured["modules"]): c.execute("INSERT INTO curriculum_modules(plan_id,module_index,title,duration_minutes,status) VALUES(?,?,?,?,?)",(cur.lastrowid,index,module["title"],module["duration_minutes"],"current" if index==0 else "upcoming"))
    return redirect(url_for("curriculum_edit",plan_id=cur.lastrowid))

@app.route("/curriculum/<int:plan_id>/print")
def curriculum_print(plan_id): return redirect(url_for("curriculum_view",plan_id=plan_id,print="1"))

@app.route("/quizzes",methods=["GET","POST"])
def quizzes():
    result=None
    with db() as c:
        students=c.execute("SELECT id,name FROM students ORDER BY name").fetchall()
        curricula=c.execute("SELECT id,subject,topic,status,structured_json,edited_content,student_id FROM plans ORDER BY id DESC").fetchall()
        saved=c.execute("SELECT q.*,s.name student_name,(SELECT COUNT(*) FROM quiz_attempts qa WHERE qa.quiz_id=q.id) attempts FROM quizzes q LEFT JOIN students s ON s.id=q.student_id ORDER BY q.id DESC LIMIT 12").fetchall()
    if request.method=="POST":
        try:
            topic=request.form.get("topic","").strip()[:160]; subject=request.form.get("subject","Computer Science").strip()[:100]
            objectives=[x.strip() for x in request.form.get("objectives","").splitlines() if x.strip()]
            student_id=request.form.get("student_id") or None
            curriculum_id=request.form.get("curriculum_id")
            if curriculum_id:
                with db() as c: plan=c.execute("SELECT * FROM plans WHERE id=?",(curriculum_id,)).fetchone()
                if not plan: raise ValueError("Selected curriculum was not found.")
                plan_data=parse_curriculum_content(plan["edited_content"] or plan["structured_json"] or plan["content"],plan["subject"],plan["topic"])
                topic=plan["topic"]; subject=plan["subject"]
                objectives=plan_data["learning_objectives"]
                student_id=student_id or plan["student_id"]
            if not topic: raise ValueError("Enter a quiz topic or choose a saved curriculum.")
            quiz,mode=generate_quiz(topic,subject,objectives,count=int(request.form.get("count",5)))
            with db() as c: cur=c.execute("INSERT INTO quizzes(student_id,title,subject,topic,mode,questions_json,original_questions_json,status) VALUES(?,?,?,?,?,?,?,?)",(student_id,quiz["title"],subject,topic,mode,json.dumps(quiz),json.dumps(quiz),"draft"))
            result={"id":cur.lastrowid,"quiz":quiz,"mode":mode}
        except Exception as exc: flash("Could not generate quiz: "+str(exc),"error")
    return render_template("quizzes.html",students=students,curricula=curricula,saved=saved,result=result)

@app.route("/quizzes/<int:quiz_id>",methods=["GET","POST"])
def take_quiz(quiz_id):
    with db() as c:
        quiz=c.execute("SELECT * FROM quizzes WHERE id=?",(quiz_id,)).fetchone()
        if not quiz: abort(404)
        attempts=c.execute("SELECT * FROM quiz_attempts WHERE quiz_id=? ORDER BY id DESC LIMIT 10",(quiz_id,)).fetchall()
        students=c.execute("SELECT id,name FROM students ORDER BY name").fetchall()
    content=validate_quiz(json.loads(quiz["edited_questions_json"] or quiz["original_questions_json"] or quiz["questions_json"])); result=None
    if request.method=="POST":
        scored=score_quiz(content["questions"],request.form)
        sid=request.form.get("student_id") or None
        with db() as c: c.execute("INSERT INTO quiz_attempts(quiz_id,student_id,score,answers_json) VALUES(?,?,?,?)",(quiz_id,sid,scored["percent"],json.dumps(scored)))
        result=scored
    return render_template("quiz_take.html",quiz=quiz,content=content,attempts=attempts,students=students,result=result)

@app.route("/quizzes/<int:quiz_id>/edit",methods=["GET","POST"])
def quiz_edit(quiz_id):
    with db() as c: quiz=c.execute("SELECT * FROM quizzes WHERE id=?",(quiz_id,)).fetchone()
    if not quiz: abort(404)
    raw=quiz["edited_questions_json"] or quiz["original_questions_json"] or quiz["questions_json"]
    current=json.dumps(validate_quiz(json.loads(raw)),indent=2) if request.method=="GET" else request.form.get("questions_json",raw)
    if request.method=="POST":
        try:
            data=validate_quiz(json.loads(current))
            with db() as c: c.execute("UPDATE quizzes SET title=?,edited_questions_json=?,status='edited',updated_at=CURRENT_TIMESTAMP WHERE id=?",(data["title"],json.dumps(data),quiz_id))
            flash("Quiz edits saved. The generated original answer key is preserved.","success")
            return redirect(url_for("take_quiz",quiz_id=quiz_id))
        except Exception as exc: flash("Quiz changes were not saved: "+str(exc),"error")
    return render_template("quiz_edit.html",quiz=quiz,questions_json=current)

@app.route("/quizzes/<int:quiz_id>/export.csv")
def quiz_export(quiz_id):
    with db() as c:
        quiz=c.execute("SELECT * FROM quizzes WHERE id=?",(quiz_id,)).fetchone()
        if not quiz: abort(404)
        attempts=c.execute("SELECT score,answers_json,created_at FROM quiz_attempts WHERE quiz_id=? ORDER BY id",(quiz_id,)).fetchall()
    out=io.StringIO(); writer=csv.writer(out); writer.writerow(["quiz","score_percent","attempted_at","answers"])
    title=csv_safe(quiz["title"])
    writer.writerows([[title,r["score"],r["created_at"],r["answers_json"]] for r in attempts])
    return Response(out.getvalue(),mimetype="text/csv",headers={"Content-Disposition":f"attachment; filename=quiz_{quiz_id}_attempts.csv"})

@app.route("/analytics")
def analytics():
    with db() as c:
        observed=[dict(r) for r in c.execute("SELECT subject,final_score,created_at FROM assessments WHERE final_score IS NOT NULL ORDER BY id")]
        path_counts={r[0]:r[1] for r in c.execute("SELECT path,COUNT(*) FROM recommendations GROUP BY path")}
        predicted=[dict(r) for r in c.execute("SELECT p.predicted_score,a.final_score,p.created_at FROM predictions p JOIN assessments a ON a.id=p.assessment_id ORDER BY p.id")]
        quality=c.execute("SELECT COUNT(*) total, SUM(CASE WHEN final_score IS NULL THEN 1 ELSE 0 END) unlabeled, SUM(CASE WHEN imputed_features IS NOT NULL AND imputed_features NOT IN ('[]','') THEN 1 ELSE 0 END) partial FROM assessments").fetchone()
        subjects=[dict(r) for r in c.execute("SELECT subject,COUNT(*) sample_count,AVG(final_score) observed_avg FROM assessments WHERE final_score IS NOT NULL GROUP BY subject HAVING COUNT(*)>=2 ORDER BY subject")]
    return render_template("analytics.html",observed=observed,path_counts=path_counts,predicted=predicted,quality=quality,subjects=subjects,metrics=MODEL["metrics"] if MODEL else {})

@app.route("/reports")
def reports():
    with db() as c:
        predictions=c.execute("SELECT p.id,s.name,p.predicted_score,p.path,p.explanation,p.created_at FROM predictions p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC LIMIT 500").fetchall()
        plans=c.execute("SELECT p.id,p.subject,p.topic,p.mode,p.status,p.created_at,s.name FROM plans p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC LIMIT 200").fetchall()
        quizzes=c.execute("SELECT q.id,q.title,q.topic,q.mode,q.created_at,COUNT(a.id) attempts,AVG(a.score) avg_score FROM quizzes q LEFT JOIN quiz_attempts a ON a.quiz_id=q.id GROUP BY q.id ORDER BY q.id DESC LIMIT 200").fetchall()
    return render_template("reports.html",predictions=predictions,plans=plans,quizzes=quizzes)

def csv_safe(value):
    if isinstance(value,str) and value[:1] in {"=","+","-","@","\t","\r"}: return "'"+value
    return value

def csv_response(filename,headers,rows):
    out=io.StringIO(); writer=csv.writer(out); writer.writerow(headers); writer.writerows([[csv_safe(value) for value in tuple(r)] for r in rows])
    return Response(out.getvalue(),mimetype="text/csv",headers={"Content-Disposition":f"attachment; filename={filename}"})

@app.route("/reports/predictions.csv")
def export_predictions():
    with db() as c: rows=c.execute("SELECT s.name,p.predicted_score,p.path,p.explanation,p.created_at FROM predictions p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC").fetchall()
    return csv_response("edunexa_predictions.csv",["learner","predicted_score","learning_path","rationale","created_at"],rows)

@app.route("/reports/plans.csv")
def export_plans():
    with db() as c: rows=c.execute("SELECT s.name,p.subject,p.topic,p.content,p.mode,p.status,p.created_at FROM plans p LEFT JOIN students s ON s.id=p.student_id ORDER BY p.id DESC").fetchall()
    return csv_response("edunexa_curricula.csv",["learner","subject","topic","curriculum_json","generation_mode","status","created_at"],rows)

@app.route("/reports/assessments.csv")
def export_assessments():
    with db() as c: rows=c.execute("SELECT s.name,a.subject,a.topic,a.cla1,a.cla2,a.assignment,a.attendance,a.previous_score,a.final_score,a.created_at FROM assessments a LEFT JOIN students s ON s.id=a.student_id ORDER BY a.id DESC").fetchall()
    return csv_response("edunexa_assessments.csv",["learner","subject","topic",*FEATURES,"observed_score","created_at"],rows)

@app.route("/model-report")
def model_report(): return render_template("model_report.html",metrics=MODEL["metrics"] if MODEL else None,importance=feature_importance(MODEL) if MODEL else [],error=MODEL_ERROR)

@app.route("/about")
def about(): return render_template("about.html")

@app.route("/api/health")
def api_health(): return {"status":"ok","model_loaded":MODEL is not None,"mode":"local demonstration"}

if __name__=="__main__": app.run(debug=os.getenv("FLASK_DEBUG","0")=="1")
