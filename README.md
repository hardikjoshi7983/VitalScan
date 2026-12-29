# VitalScan AI

**An educational health-pattern analysis web app that combines numeric health measurements with symptom text, using a Keras ANN and a BioBERT transformer.**

Built with **FastAPI** (backend), **TensorFlow/Keras + BioBERT** (ML), and a plain **HTML + CSS** frontend served through Jinja2 templates.

> ⚠️ **Disclaimer:** VitalScan is an experimental learning/portfolio project. Its outputs are **not** medical diagnoses and are **not** clinically validated. Do not use it for emergencies or treatment decisions. Always consult a licensed physician.

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Project Structure](#project-structure)
4. [How It Works](#how-it-works)
5. [Installation](#installation)
6. [Train the Model](#train-the-model)
7. [Run the App](#run-the-app)
8. [Routes](#routes)
9. [Frontend (HTML + CSS)](#frontend-html--css)
10. [PDF Reports](#pdf-reports)
11. [Secondary API (`main.py`)](#secondary-api-mainpy)
12. [Known Issues & Limitations](#known-issues--limitations)
13. [Roadmap](#roadmap)
14. [License](#license)

---

## Features

- **Health profile form**: name, age, BMI, glucose, blood pressure, cholesterol, insulin, heart rate, sleep hours, and a free-text symptom description.
- **Multimodal model**: numeric inputs (age, BMI, glucose) go through an ANN branch; symptom text goes through a frozen **BioBERT** branch; both are fused into one prediction.
- **Eight health patterns** ranked by score: Elevated BMI, Type 2 diabetes-related, Insulin-resistance-related, Cardiovascular, Blood pressure, Resting heart rate, Cholesterol/lipid, Sleep duration.
- **Guidance for every pattern**: possible symptoms, suggested next steps, and when to seek urgent care.
- **Health snapshot chart**: horizontal bars for BMI, glucose, BP, cholesterol, insulin, heart rate, and sleep.
- **Factor impact values**: simple age / BMI / glucose impact numbers per pattern.
- **PDF download**: one-page "VitalScan Clinical Snapshot" generated with ReportLab.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11, FastAPI, Uvicorn |
| ML | TensorFlow 2.14.1 / Keras, scikit-learn, NumPy, pandas |
| NLP | Hugging Face Transformers 4.38.2, `dmis-lab/biobert-base-cased-v1.2` |
| Serialization | joblib (scaler), Keras model file |
| Frontend | **HTML5 + CSS3**, Jinja2 templates |
| PDF | ReportLab |
| Database (schema only) | MySQL (`schema.sql`) |

---

## Project Structure

```text
VitalScan/
├── app.py                    # Main FastAPI web app (the one you run)
├── main.py                   # Separate, optional PDF-report API
├── report_generator.py       # ReportLab PDF builder used by main.py
├── train_multimodel.py       # Trains the BioBERT + ANN model
├── requirements.txt
├── schema.sql                # MySQL schema (not yet used by app.py)
├── .python-version           # 3.11.9
├── .env.example              # MySQL settings template
├── .gitignore
├── .gitattributes
├── README.md
│
├── artifacts/                # Created by training
│   ├── keras_multimodal.keras
│   └── numeric_scaler.joblib
│
├── models/                   # Used only by main.py
│   ├── __init__.py
│   ├── advanced_predictor.py # build_health_ann(), build_health_transformer()
│   └── pipeline.py           # generate_health_scores()
│
├── weights/                  # Optional: ann_model.keras for main.py
│
├── templates/                # Jinja2 + HTML
│   ├── index.html
│   ├── profile.html
│   ├── report.html
│   └── next_steps.html
│
└── static/                   # CSS / images / (optional JS)
    ├── css/
    └── images/
```

> **Note:** Some files were uploaded with a leading underscore (`_env`, `_gitignore`, `_gitattributes`, `_python-version`). Rename them to `.env.example`, `.gitignore`, `.gitattributes`, and `.python-version` in your repository. Also place `__init__.py`, `advanced_predictor.py`, and `pipeline.py` inside a `models/` folder, because `main.py` imports `models.pipeline`.

---

## How It Works

```text
User fills /profile form
        │
        ▼
POST /predict
   ├── numeric: age, bmi, glucose ──▶ StandardScaler ──▶ ANN branch ─┐
   │                                                                 ├─▶ Concatenate ─▶ Dense ─▶ Sigmoid ─▶ base score
   └── symptoms_text ──▶ BioBERT tokenizer (max_len 64) ──▶ BioBERT ─┘
        │
        ▼
Base score is scaled by a per-pattern factor to produce 8 pattern scores
        │
        ▼
Report stored in memory (REPORT_CACHE) ─▶ redirect to /report/{id}
        │
        ├── /next-steps/{id}     (guidance page)
        └── /download-pdf/{id}   (PDF snapshot)
```

**Pattern scoring (in `app.py`):** the model outputs a single value. Each pattern score is `base_score × factor` (e.g. 1.3 for BMI, 0.7 for sleep), clamped between 5% and 99%.

**Explainability values:** these are simple formulas, not SHAP:

```text
age_impact     = (age − 40) × 0.2
bmi_impact     = (bmi − 25) × 0.5
glucose_impact = (glucose − 100) × 0.1
```

---

## Installation

**Prerequisites:** Python 3.11 (see `.python-version`), pip, Git, and an internet connection for the first BioBERT download.

```bash
# 1. Clone
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Environment file (only needed if you add MySQL later)
cp .env.example .env        # Windows: copy .env.example .env
```

`.env.example`:

```env
MYSQL_USER=root
MYSQL_PASSWORD=your_mysql_password
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=healthinsight
```

Never commit your real `.env`.

---

## Train the Model

```bash
python train_multimodel.py
```

This will:

1. Generate **200 synthetic samples** (age, BMI, glucose, symptom text, random 0/1 target).
2. Fit a `StandardScaler` and save it to `artifacts/numeric_scaler.joblib`.
3. Build and train the BioBERT + ANN model for 2 epochs.
4. Save the model to `artifacts/keras_multimodal.keras`.

---

## Run the App

```bash
uvicorn app:app --reload
```

Then open <http://127.0.0.1:8000>. API docs are at <http://127.0.0.1:8000/docs>.

You can also run `python app.py`, which starts Uvicorn on port 8000.

---

## Routes

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Landing page (`index.html`) |
| GET | `/profile` | Health form (`profile.html`) |
| POST | `/predict` | Runs the model, stores the report, redirects (303) to the report |
| GET | `/report/{report_id}` | Results page (`report.html`) |
| GET | `/next-steps/{report_id}` | Guidance page (`next_steps.html`) |
| GET | `/download-pdf/{report_id}` | Downloads the PDF snapshot |
| GET | `/static/...` | CSS, images, and other static files |

If a `report_id` is not found (for example after a server restart), the user is redirected to `/profile`.

---

## Frontend (HTML + CSS)

The frontend is plain HTML and CSS rendered by Jinja2. No JavaScript framework is required.

### Template variables

**`profile.html`** (form page)

| Variable | Meaning |
|----------|---------|
| `error` | `None` or an error string to display above the form |

The form must `POST` to `/predict` with these input `name` attributes:

```text
name, age, bmi, glucose, systolic_bp, diastolic_bp,
cholesterol, insulin, heart_rate, sleep_hours, symptoms_text
```

**`report.html`** and **`next_steps.html`** receive a single `result` object:

```text
result.report_id
result.name
result.age
result.bmi
result.metrics            # raw submitted form values
result.disclaimer
result.chart[]            # label, value, max, unit, width (0–100, use for bar width %)
result.risks[]            # sorted highest score first:
    .disease  .title  .short  .score  .model
    .symptoms  .next_steps  .urgent
    .explainability.age  .explainability.bmi  .explainability.glucose
```

### Example snippets

Form:

```html
<form method="post" action="/predict">
  <input type="text"   name="name"  required>
  <input type="number" name="age"   required>
  <input type="number" name="bmi"   step="0.1" required>
  <input type="number" name="glucose" required>
  <!-- systolic_bp, diastolic_bp, cholesterol, insulin, heart_rate, sleep_hours -->
  <textarea name="symptoms_text"></textarea>
  <button type="submit">Analyze</button>
</form>
```

Chart bars (pure CSS, driven by `item.width`):

```html
{% for item in result.chart %}
  <div class="bar-row">
    <span>{{ item.label }}: {{ item.value }} {{ item.unit }}</span>
    <div class="bar"><div class="bar-fill" style="width: {{ item.width }}%"></div></div>
  </div>
{% endfor %}
```

Risk cards:

```html
{% for r in result.risks %}
  <article class="risk-card">
    <h3>{{ r.title }}</h3>
    <p class="score">{{ r.score }}%</p>
    <p>{{ r.symptoms }}</p>
    <p class="urgent">{{ r.urgent }}</p>
  </article>
{% endfor %}
```

Link static files with `<link rel="stylesheet" href="/static/css/style.css">`.

---

## PDF Reports

The **`/download-pdf/{report_id}`** route in `app.py` builds a one-page PDF with the patient's name, age, BMI, date, each pattern's score with BMI/glucose impact values, and a medical disclaimer.

Sample output files: `VitalScan_Report_<first-8-chars-of-id>.pdf`.

`report_generator.py` is a separate generator used only by `main.py`.

---

## Secondary API (`main.py`)

`main.py` is an independent FastAPI app with CORS enabled. It is **not** needed for the web UI.

```bash
uvicorn main:app --reload --port 8001
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Status message |
| POST | `/generate-report` | Accepts JSON, returns a PDF |

Example request body:

```json
{
  "name": "Jane Doe",
  "bmi": 27.5,
  "heart_rate": 78,
  "cholesterol": 190,
  "sleep_hours": 6.5
}
```

It uses a 4-input ANN from `models/advanced_predictor.py`. If `weights/ann_model.keras` does not exist, `pipeline.py` builds an **untrained** model, so scores are meaningless until you train and save real weights.

---

## Known Issues & Limitations

**Bugs to fix**

1. **Model filename mismatch.** `train_multimodel.py` saves `keras_multimodal.keras`, but `app.py` loads `keras_multimodal.h5`. Make both use the same filename, or the app will print "Could not load models" and show an error on `/predict`.
2. **PDF impact values show `%`.** The impact numbers are not percentages; remove the `%` sign in the PDF text.
3. **PDF files pile up.** `/download-pdf` writes each PDF into the working directory and never deletes it. Use a temp folder or an in-memory buffer.
4. **`main.py` needs a `models/` package.** Make sure `models/__init__.py`, `advanced_predictor.py`, and `pipeline.py` are in place.
5. **Form values are not validated.** Empty or invalid numbers raise an error; the form shows the error message.

**Design limitations**

- The training data is **synthetic with random labels**, so the model has learned nothing medically meaningful.
- The eight pattern scores come from **one model output multiplied by hand-set factors**; they are not eight trained classifiers.
- Only **age, BMI, and glucose** feed the model. Blood pressure, cholesterol, insulin, heart rate, and sleep appear only in the chart.
- Explainability values are simple formulas, not SHAP or LIME.
- Reports live in an **in-memory dictionary** and disappear on restart.
- `schema.sql` exists, but `app.py` does not connect to MySQL yet.
- Health data is sensitive. Do not deploy publicly without privacy, security, and consent safeguards.

---

## Roadmap

- [ ] Fix the `.h5` / `.keras` filename mismatch
- [ ] Train on a real, properly labelled dataset
- [ ] Train separate models (or a multi-output model) for each pattern
- [ ] Use all form inputs as model features
- [ ] Real explainability (SHAP)
- [ ] Persist reports in MySQL
- [ ] Input validation with Pydantic
- [ ] Docker setup

---



---

*Built for learning and demonstration purposes only.*

