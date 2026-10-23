# EduNexa AI

**Generative AI-Powered Curriculum Designer for Smart Education**  
*Personalized learning. Intelligent curriculum. Measurable progress.*

EduNexa AI is a local academic prototype that connects assessment records, a trained score regression model, transparent learning-path rules, structured curriculum generation, educator review, practice quizzes, analytics, and exports. It is built to be explainable and demonstrable; it is not validated for school decisions or institutional deployment.

> **Synthetic-data notice:** The bundled sample has 180 synthetic rows and an illustrative target formula. Its holdout metrics demonstrate an executable ML pipeline only. They do not establish real-world accuracy, fairness, or educational impact. Never use these predictions for grading, placement, or high-impact decisions.

## Abstract and motivation

One-size-fits-all materials can miss a learner's current understanding. EduNexa AI demonstrates a workflow for translating available assessment evidence into a score estimate, a reviewable learning-path suggestion, and an editable teaching plan. Educators remain responsible for interpreting evidence, selecting a pathway, and reviewing generated materials.

## Objectives and scope

- Validate and map common assessment datasets from CSV and Excel.
- Train and persist a Random Forest regressor with leakage-safe preprocessing and a simple baseline comparison.
- Keep observed assessments, model estimates, and recommendations as distinct records.
- Track student profiles, assessment history, recommendation history, curricula, module progress, quiz attempts, and model evaluation metadata.
- Generate structured curricula through the optional OpenAI Responses API or a clearly labeled offline template.
- Support educator editing and approval, multiple-choice quiz scoring, charts, and CSV reporting.

## Functional modules

1. **Landing and educator dashboard** — database-derived learner and assessment counts, observed score distribution, recommendation mix, recent activity, curriculum drafts, and model status.
2. **Learner directory and profiles** — add, search, paginate, edit, and delete local profiles; view observed score trends, model estimate history, recommendation history, topic evidence, curricula, and quiz attempts.
3. **Dataset import center** — CSV/XLS/XLSX validation, explicit column mapping, duplicate/missing-value reporting, a preview, and an intentional import step. Missing model inputs are retained as missing, labeled, and median-imputed inside the trained pipeline for prediction. At least one valid feature is required for a row.
4. **Prediction studio** — single learner predictions, educator path override, global feature importance, model evaluation, and one-feature-at-a-time local sensitivity relative to training medians. Sensitivity is descriptive, not causal.
5. **Batch predictions** — run estimates over uploaded rows, persist the batch activity, sort the result table, and export predictions.
6. **Curriculum studio** — learner context, subject, level, topic, objectives, prerequisites, performance, difficulty, format, study time, and sessions feed a structured curriculum schema. Drafts are saved with generation provenance. Educators can edit validated JSON, retain the original draft, approve, duplicate, print, and track pathway module progress.
7. **Adaptive quiz builder** — generate and save a topic quiz or base one on a saved curriculum; take it in-app; automatically score multiple-choice responses against the saved key; review explanations; save attempts and export results. Offline questions check general learning practices and need educator editing into subject-specific items.
8. **Analytics and reports** — real observed score trends, path history, paired predicted/observed charts, model card, and CSV exports for assessments, predictions, curricula, and quiz attempts.

## Architecture and data flow

```mermaid
flowchart LR
  A[Student assessment] --> B[Validation and column mapping]
  B --> C[Preprocessing and median imputation]
  C --> D[Random Forest regression]
  D --> E[Path recommendation rules]
  E --> F[Structured curriculum provider]
  F --> G[Educator edit and approval]
  G --> H[Learning modules and quiz attempts]
  H --> I[New observed assessment]
  I --> E
  B --> J[(SQLite)]
  D --> J
  E --> J
  F --> J
  H --> J
  J --> K[Dashboard, analytics, exports]
```

### Persistence model

```mermaid
erDiagram
  STUDENTS ||--o{ ASSESSMENTS : records
  ASSESSMENTS ||--o{ PREDICTIONS : input_for
  STUDENTS ||--o{ PREDICTIONS : receives
  STUDENTS ||--o{ PLANS : linked_to
  PLANS ||--o{ CURRICULUM_MODULES : sequences
  ASSESSMENTS ||--o{ RECOMMENDATIONS : informs
  STUDENTS ||--o{ RECOMMENDATIONS : history
  STUDENTS ||--o{ QUIZZES : assigned
  QUIZZES ||--o{ QUIZ_ATTEMPTS : has
  STUDENTS ||--o{ QUIZ_ATTEMPTS : completes
```

## Machine-learning workflow

The primary task is numerical regression: estimate `final_score` from `cla1`, `cla2`, `assignment`, `attendance`, and `previous_score`. The sample generator is seeded; scores are synthetic and include noise. A seeded 80/20 split is performed before fitting. Median imputation and scaling are inside a scikit-learn `Pipeline` with a `ColumnTransformer`, followed by a `RandomForestRegressor` with 240 trees. The persisted bundle includes model, schema, metrics, timestamp, version, and training-set reference medians for local sensitivity checks.

The model is compared with a simple training-mean baseline using MAE and RMSE; R² is also reported. The current measured run is:

| Metric | Result |
|---|---:|
| Training rows | 144 |
| Holdout rows | 36 |
| Random Forest MAE | 5.94 score points |
| Random Forest RMSE | 7.54 score points |
| Random Forest R² | 0.589 |
| Training-mean baseline MAE | 9.07 score points |
| Training-mean baseline RMSE | 11.78 score points |

These values are from the generated synthetic data only and can change when retraining code or dependencies change. A single small holdout is not evidence of generalization. No cross-validation, calibration, subgroup evaluation, or real-data evaluation is claimed.

### Learning-path rules

Defaults in `config.py`: Remedial below 50; Standard from 50 to below 70; Advanced from 70 to below 85; Enrichment at 85 or above. They are configurable rules, not mastery standards. Prediction recommendations can be overridden. When a real observed score is recorded, a new recommendation-history record is created from that observed score; earlier recommendations remain intact.

## Curriculum generation and provider provenance

The generation layer separates `CurriculumProvider` from Flask routes. `OpenAIResponsesProvider` asks for structured JSON; `validate_curriculum` checks required fields, module bounds, duration, and activities before storage. Provider errors or missing credentials select `LocalTemplateProvider`, and the stored mode describes which route ran. Template mode is not an LLM. Both outputs are drafts and need educator review. Quiz answer keys are checked for structure, not verified for subject-matter truth.

When API mode is enabled, the entered subject/topic/objectives/level/performance context is sent to OpenAI. Avoid including names or identifiers. API use may incur provider charges and requires an account/key; the local demo does not require a key.

## Dataset schema

| Field | Purpose | Range |
|---|---|---:|
| `student_name` | Optional local display label | Text |
| `cla1`, `cla2` | Prior assessment scores | 0–100 |
| `assignment` | Assignment performance | 0–100 |
| `attendance` | Attendance percentage; 0–1 fractions are normalized | 0–100 |
| `previous_score` | Previous academic score | 0–100 |
| `final_score` | Optional observed outcome / training target | 0–100 |
| `subject`, `topic` | Optional context fields | Text |

Automatic aliases include CLA 1/2, assessment 1/2, assignment score, attendance percentage, previous academic performance, final exam score, and student name. To map other names, enter mappings such as `cla1:Midterm I, cla2:Midterm II` in the import form. Files are size-limited to 8 MB. The preview cache is held in process memory for up to 15 minutes; source files are not written to disk. Rows without any usable numeric model feature are rejected. Partial rows retain raw missingness and are median-imputed in the ML pipeline; the profile and import report identify missing inputs.

## Routes and API surface

| Route | Purpose |
|---|---|
| `/` | Product landing page |
| `/dashboard` | Current database-derived overview |
| `/students`, `/students/<id>` | Learner directory and profile |
| `/students/<id>/assessments` | Record observed assessment results |
| `/upload` | Validate, map, preview, and import data |
| `/predict`, `/batch` | Single and batch model inference |
| `/curriculum` and `/curriculum/<id>` | Generate and review saved curricula |
| `/quizzes`, `/quizzes/<id>`, `/quizzes/<id>/edit` | Build, take, validate edits, and score quizzes |
| `/analytics`, `/model-report`, `/reports` | Charts and evaluation/report views |
| `/reports/*.csv`, `/quizzes/<id>/export.csv` | CSV exports |
| `/api/health` | Local status JSON |

## Setup and execution

Python 3.10+ is supported; this workspace used Python 3.11.7. From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env
```

Set a long, private `FLASK_SECRET_KEY` in `.env`. Optional API generation:

```dotenv
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-4o-mini
```

Never commit `.env`. Without `OPENAI_API_KEY`, template generation remains available.

```bash
python generate_dataset.py
python train_model.py
python app.py
```

Visit <http://127.0.0.1:5000>. SQLite initializes at `data/smart_education.db`. The app loads `models/performance_pipeline.joblib` at startup and does not retrain per request. A small explicit SQLite schema-upgrade routine adds new fields and rebuilds the original assessment table with nullable feature columns while preserving existing rows. There is no dedicated migration CLI yet.

## Tests and quality checks

```bash
python -m pytest -q
python -m compileall -q app.py config.py database services generate_dataset.py train_model.py tests
ruff check .
```

External API calls are mocked in tests. Tests cover model training/loading/inference, validation and mapping, CSV/Excel reads, partial-feature handling, route rendering, student edits/deletion, CSRF enforcement, curriculum validation/review/module progress, local fallback, quiz editing and original-key preservation, quiz scoring, batch predictions, and exports.

## Security, privacy, and responsible use

Forms use a session-backed CSRF token, route values are validated, SQL uses parameterized statements, templates autoescape text, and file uploads are extension/size limited. There is no authentication, educator account system, or role-based access control. This is not ready for public or institutional deployment. Before deployment, add authentication/authorization, secure secret management, stronger CSRF/session policies, rate limits, audit/retention controls, backups, security review, provider-data review, and institutional privacy approvals. Use pseudonymous demo data only.

Predictions are estimates and recommendations are inspectable rules; neither diagnoses a learning need nor measures ability. Topic-level strengths/revision signals appear only from repeated observed scores, and the interface labels them as evidence signals. Assessment changes after a curriculum are descriptive and do not imply the curriculum caused the change. Generated material may be wrong, mismatched, or incomplete; educators must review it.

## Screenshots and portfolio presentation

Run the local app and capture genuine screenshots of the dashboard, profile, prediction explanation, import report, curriculum studio/review, and quiz results. Do not use synthetic mock screenshots. This repository includes `.gitignore` and `.env.example`; model/database artifacts and secrets are excluded. Review the synthetic-data notice and metrics before changing repository visibility or deploying the app. The prototype has not been deployed.

For an academic presentation: explain the data path from validation through preprocessing and the Random Forest; distinguish a predicted score from an observed score and a rule-based recommendation; show the structured provider interface and local template fallback; then demonstrate curriculum editing, approval, module completion, and quiz scoring. State clearly that the sample and its evaluation metrics are synthetic demonstrations.

## Known limitations and future work

- The current local persistence layer uses parameterized `sqlite3` plus explicit schema upgrades because Flask-SQLAlchemy and Flask-WTF were not installed in the inspected environment. SQLAlchemy core was present but not used. The implementation can migrate to an ORM later.
- No login/roles; local demonstration only.
- Offline quiz questions assess general learning process and require educator adaptation for subject-specific exams.
- Imported data mapping is a concise text mapping field rather than a drag-and-drop column mapper.
- PDF output is browser print-to-PDF; no server-side PDF document is generated.
- Chart.js and Bootstrap are loaded from CDNs, so those visual libraries require browser network access.
- No cross-validation, calibration, subgroup analysis, real-data model evaluation, or demonstrated educational-outcome study.
- Future work: ORM migrations, authentication, richer quiz question types, objective-specific quiz review, data-retention controls, robust mapping UI, accessible offline chart assets, evaluation on consented representative data, and model fairness/calibration checks.
