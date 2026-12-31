# 🩺 Maternal Health Risk Predictor | Dual-Architecture Streamlit & LIME XAI

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=flat&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-yellowgreen?style=flat)
![LIME](https://img.shields.io/badge/XAI-LIME-purple?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://maternal-health-risk-app-no-api.streamlit.app/)

## 📌 Overview

**Maternal Health Risk Predictor** is an interactive clinical risk-triage application that estimates pregnancy-related risk across three categories—**Low Risk**, **Mid Risk**, and **High Risk**—from six physiological vital signs. Beyond delivering a prediction, the repository is intentionally structured as a side-by-side reference comparing **two real-world machine learning deployment architectures** that share the exact same underlying model and user experience:

1. **Monolithic In-Process Edition (`Not_API/`):** A self-contained Streamlit dashboard (`Not_API/streamlit_app.py` + `Not_API/function.py`) that loads the serialized pipeline (`best_hp_model.joblib`), background dataset (`lime_training_data.npy`), and feature metadata (`feature_names.joblib`) directly into process memory. Preprocessing, CatBoost inference, and Local Interpretable Model-agnostic Explanations (LIME) all execute locally in Python with zero network round-trips.
2. **Decoupled Microservice Client (`Use_API/`):** A lightweight Streamlit presentation layer (`Use_API/streamlit_app.py`) containing zero model files or ML dependencies. It collects the same six vital signs, serializes them into a form-encoded HTTP payload, and sends two sequential REST requests (`POST /predict` and `POST /explain`) to a remote FastAPI backend service.

Every prediction is paired with class-wise probability breakdowns, Streamlit progress bars, and an embedded dark-mode LIME explanation so a visitor can see not only *what* the model predicted, but *which vital signs pushed the score toward or away from that risk tier*.

### 🔗 Live Deployments
* **Monolithic Direct App (Fully Functional):** [maternal-health-risk-app-no-api.streamlit.app](https://maternal-health-risk-app-no-api.streamlit.app/) — runs both inference and LIME directly in-process using the artifacts bundled in this repository.
* **API-Consumer Client App (Demonstration Only):** [maternal-health-risk-app-use-api.streamlit.app](https://maternal-health-risk-app-use-api.streamlit.app/) — targets the legacy remote FastAPI Space (`https://silvio0-maternal-health-api.hf.space`), which is currently inactive (`HTTP 404`). Submitting the form on this variant intentionally demonstrates client-side `[API Error]` / `[NETWORK ERROR]` handling resilience rather than live inference.

> ⚠️ **Medical Disclaimer:** This is an educational and portfolio project trained on a small historical dataset (452 cleaned rows from rural Bangladesh). It is **not** a medical device, must not be used for diagnosis or clinical decisions, and cannot replace consultation with a qualified healthcare professional.

---

## ✨ Key Features

* 🏗️ **Side-by-side deployment comparison.** Both `Not_API/` and `Use_API/` expose an identical clinical input form, hero styling, result card, progress bars, and LIME dark-mode panel. Reading both folders side by side makes it easy to compare how artifact loading, timeout handling, HTTP error routing, and memory footprints differ between a monolith and a microservice client.
* 🩺 **Three-tier maternal risk triage.** Estimates whether a patient's six vital signs correspond to **Low Risk**, **Mid Risk**, or **High Risk**, displaying both the winning class and the exact rounded percentages for all three classes. Three color-labelled progress bars make close calls immediately visible instead of hiding uncertainty behind a single label.
* 🧠 **Interactive LIME explainability.** Every prediction triggers a `LimeTabularExplainer` run that approximates how each preprocessed vital sign influenced the probability of the three risk classes. The generated HTML/SVG chart is injected inside a custom dark-mode container (`components.html(..., height=850, scrolling=True)`) so text labels, bars, and tables stay readable against the dashboard theme.
* 🛡️ **Structured error routing.** Both applications wrap model initialization, DataFrame creation, prediction, HTTP calls, and LIME generation in granular exception handlers that classify failures (`FileNotFoundError`, `ConnectionError`, `Timeout`, `JSONDecodeError`, `KeyError`, `TypeError`, `ValueError`, `AttributeError`, `NotFittedError`) and halt safely with `st.stop()` instead of dumping raw tracebacks onto the screen.
* ⚡ **Resource-cached local inference.** In `Not_API/function.py`, `@st.cache_resource` loads `best_hp_model.joblib`, `lime_training_data.npy`, and `feature_names.joblib` once per server process rather than on every UI rerun. Artifact paths are resolved dynamically relative to the file (`Path(__file__).resolve().parent.parent / "Maternal-Health-Risk-Model"`), so the monolithic app launches reliably from either the repository root or inside `Not_API/`.
* 📝 **Batched form submission.** Wrapping all six physiological inputs inside `st.form("maternal_health_form")` prevents Streamlit from triggering redundant script reruns or API calls whenever a user adjusts a single number. Inference and explanation only execute once the user clicks **Analyze Health Risk**.

---

## 🎯 Context & Problem Statement

### 🏥 The Clinical & Trust Problem
Pregnancy complications such as preeclampsia, gestational hypertension, and hyperglycemia often develop through subtle shifts across routine vital signs before becoming acute emergencies. In rural or resource-constrained clinics, fast risk triage helps frontline staff decide which patients should be prioritized for closer monitoring or specialist referral. However, dropping a black-box classifier into a clinical workflow fails when staff cannot tell whether a "High Risk" label came from dangerously elevated blood pressure, high blood glucose, or an unusual edge case.

### 💡 The Engineering Problem
At the same time, ML engineers rarely face a pure modeling question—they have to choose **how** to serve a trained pipeline and its explainability layer. Loading CatBoost and LIME directly inside Streamlit is simple and fast to prototype, yet it couples UI scaling directly to model RAM and CPU usage. Splitting inference into a FastAPI microservice isolates heavy libraries and lets multiple clients share one model, yet it introduces network latency, serialization overhead, sequential HTTP calls (`/predict` followed by `/explain`), and remote failure modes that the frontend must handle cleanly.

### 🛠️ How This Repository Addresses Both
| Challenge | How This Project Handles It | Practical Benefit |
| :--- | :--- | :--- |
| **Black-box risk predictions** | Runs `LimeTabularExplainer` on every single prediction and renders class-level feature contributions | Shows which vital signs pushed a prediction toward Low, Mid, or High risk |
| **Monolith vs. microservice trade-offs** | Implements both `Not_API/` (in-process) and `Use_API/` (REST client) over identical inputs and outputs | Lets reviewers inspect exact architectural differences without switching repositories |
| **Silent input or artifact failures** | Enforces physiological min/max bounds in the form and routes exceptions into descriptive UI alerts | Prevents crashes from missing files, shape mismatches, bad JSON, or unreachable APIs |
| **Slow UI reloads on model loads** | Caches loaded artifacts with `@st.cache_resource` and batches inputs via `st.form` | Keeps repeated test predictions responsive on free CPU-only hosting |

---

## ⚖️ Dual-Architecture Comparison

| Dimension | Monolithic (`Not_API/`) | Microservice Client (`Use_API/`) |
| :--- | :--- | :--- |
| **Execution model** | Single Python process running Streamlit + ML + LIME | Thin Streamlit frontend calling a remote FastAPI backend |
| **Local dependencies** | Needs `scikit-learn`, `catboost`, `xgboost`, `lime`, `scipy`, `joblib`, `pandas`, `numpy` | Only needs `streamlit` and `requests` conceptually (shared `requirements.txt` in this repo) |
| **Model artifact access** | Reads `Maternal-Health-Risk-Model/*` from disk once via `@st.cache_resource` | None locally; sends form-encoded payload over HTTP POST |
| **Endpoints / functions** | Calls `prepare_data()`, `predict()`, `explain()` in `Not_API/function.py` | Sends `POST /predict` (`timeout=15s`) then `POST /explain` (`timeout=30s`) |
| **Latency profile** | Zero network overhead; CPU-bound only | Adds two sequential HTTP round-trips plus remote cold-start latency |
| **Failure modes** | Missing/corrupted artifacts, version mismatches on unpickling | DNS/connection errors, timeouts, `404`/`502` responses, invalid JSON payloads |
| **Current live status** | **Fully functional** (`maternal-health-risk-app-no-api.streamlit.app`) | **Demonstration only** (legacy HF Space returns `HTTP 404`) |

---

## 🖥️ How to Use the App & Input Fields

All six clinical measurements sit inside a balanced two-column form. Adjusting values does not trigger inference until you click **Analyze Health Risk**, and every input enforces the physiological boundaries matching the training dataset so out-of-range typos are caught at the form level.

| Field in the App | Unit | Default | Allowed Range | Clinical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **Patient Age** | Years | `25` | `10` – `70` | Maternal age at the time of checkup |
| **Systolic BP** | mmHg | `120` | `70` – `160` | Upper blood pressure when the heart contracts |
| **Diastolic BP** | mmHg | `80` | `49` – `100` | Lower blood pressure when the heart rests |
| **Blood Glucose (`BS`)** | mmol/L | `7.5` | `6.0` – `19.0` | Measured blood sugar concentration |
| **Body Temperature** | °F | `98.6` | `98.0` – `103.0` | Core body temperature in degrees Fahrenheit |
| **Heart Rate** | BPM | `75` | `60` – `90` | Resting heart rate in beats per minute |

After submission, the dashboard displays a dark-themed result card showing the uppercase predicted risk level, the formatted percentage breakdown (`Low`, `Mid`, `High`), and the highest probability labeled as **Model Confidence Score**, followed immediately by three `st.progress` bars and the scrollable **AI Decision Breakdown** LIME iframe.

---

## 📊 Quantitative Metrics

The deployed pipeline across both architectures is a hyperparameter-tuned 3-class **CatBoost Classifier** wrapped with its preprocessing step (`Preprocessing` + `Model` named steps inside `best_hp_model.joblib`).

* **Dataset Source:** UCI Maternal Health Risk Dataset (collected from rural healthcare facilities in Bangladesh)
* **Total Cleaned Samples:** `452` unique patient records (duplicates removed prior to splitting)
* **Train / Test Split:** `361` training rows (80%) / `91` held-out test rows (20%)

| Evaluation Metric | Held-Out Test Score |
| :--- | :---: |
| **Accuracy** | **71.00%** |
| **Macro Precision** | **64.95%** |
| **Macro Recall** | **63.07%** |
| **Macro F1-Score** | **63.13%** |
| **Log Loss** | **0.6590** |

The macro-averaged metrics are reported alongside accuracy because the three classes do not behave equally well: the **Mid Risk** class sits between Low Risk and High Risk with substantial overlap in vital signs, resulting in a noticeably lower per-class F1-score (~`0.29`). Reporting macro precision, recall, and F1 keeps that limitation visible rather than letting overall accuracy obscure it.

---

## 📷 Screenshots

### 1. Clinical Assessment Form
![Landing Interface](assets/home_ui.png)
*The application opens directly onto the single-page clinical input form with a dark header banner and cyan accent border. Six vital signs are split evenly into two columns with default baseline values pre-filled, so a visitor can either click Analyze Health Risk right away or adjust specific metrics such as blood pressure and glucose to test how the risk estimate responds.*

### 2. Risk Prediction & Probability Distribution
![Prediction Output](assets/prediction_output.png)
*Once submitted, the result card highlights the predicted tier (`LOW RISK`, `MID RISK`, or `HIGH RISK`), the exact percentage breakdown across all three classes, and the top probability as the Model Confidence Score. Below the card, three horizontal progress bars visualize the probability spread so close borderline cases stand out immediately.*

### 3. Local Explainability (LIME XAI Panel)
![LIME Explanation](assets/lime_explanation.png)
*The scrollable AI Decision Breakdown panel embeds LIME's tabular explanation styled with custom dark-mode CSS overrides so SVG labels, feature-weight tables, and contribution bars remain readable. It isolates which preprocessed physiological measurements pushed the specific patient record toward or away from each risk tier.*

---

## 🏗️ Architecture & Data Flow

```mermaid
flowchart TD
    A["User Input Form (6 Vital Signs)"] --> B{"Deployment Pattern"}

    B -->|"Monolithic In-Process"| C["Not_API/streamlit_app.py"]
    C --> D["Not_API/function.py"]
    D --> E["load_models() via @st.cache_resource"]
    D --> F["prepare_data() DataFrame"]
    F --> G["best_hp_model.joblib (Preprocessing + CatBoost)"]
    F --> H["LimeTabularExplainer (lime_training_data.npy)"]
    G --> I["Class Label & Probabilities"]
    H --> J["LIME Interactive HTML"]

    B -->|"Decoupled Microservice"| K["Use_API/streamlit_app.py"]
    K --> L["Form-Encoded HTTP Payload"]
    L --> M["POST /predict (timeout=15s)"]
    L --> N["POST /explain (timeout=30s)"]
    M --> O["Remote FastAPI Backend (Legacy HF Space)"]
    N --> O
    O --> P["JSON Metrics & LIME HTML"]

    I --> Q["Result Card, Progress Bars & Dark-Mode LIME Panel"]
    J --> Q
    P --> Q
```

### How `explain()` Works Internally
In `Not_API/function.py`, `explain()` separates the saved scikit-learn pipeline into `named_steps["Preprocessing"]` and `named_steps["Model"]` so LIME can perturb instances in the already-encoded feature space. Sparse matrices (if produced by encoders) are converted to dense NumPy arrays before being passed to `LimeTabularExplainer`, and the single preprocessed row is passed as a 1D vector with `num_features=10` and `top_labels=3` (`len(TARGET_LABELS)`). Notice also that `predict()` flattens `best_model.predict()` using `np.array(y_pred).flatten()` to stay compatible with estimators like CatBoost and XGBoost that may return 2D label arrays.

---

## 🧩 Tech Stack

| Layer | Tool / Library | Role in This Repository |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit (`1.69.0`) | Renders the clinical form, progress bars, error banners, and LIME iframe |
| **HTTP Client** | `requests` (`2.34.2`) | Dispatches form-encoded POST requests in `Use_API/streamlit_app.py` |
| **Data Processing** | Pandas (`3.1.2`), NumPy (`2.6.0`), SciPy (`1.18.1`) | Builds single-row input DataFrames and supports pipeline math |
| **ML Pipeline** | `scikit-learn==1.6.1`, `imbalanced-learn==0.14.2`, `catboost==1.2.10`, `xgboost==3.5.0` | Unpickles and executes the serialized preprocessing + CatBoost pipeline |
| **Explainability** | `lime` (`0.2.0.1`) | Computes local tabular feature attributions and exports HTML visualizations |
| **Serialization** | `joblib` (`1.6.0`) | Loads `best_hp_model.joblib` and `feature_names.joblib` from disk |

---

## 📁 Project Structure

```text
├── Not_API/
│   ├── function.py                               # Model caching, preprocessing, inference & LIME
│   └── streamlit_app.py                          # Monolithic Streamlit UI (in-process execution)
├── Use_API/
│   └── streamlit_app.py                          # Microservice client UI (FastAPI REST consumer)
├── Maternal-Health-Risk-Model/
│   ├── best_hp_model.joblib                      # Tuned preprocessing + CatBoost pipeline
│   ├── feature_names.joblib                      # Encoded feature labels for LIME
│   └── lime_training_data.npy                    # Preprocessed background data for LIME
├── assets/
│   ├── home_ui.png                               # Form landing page screenshot
│   ├── prediction_output.png                     # Risk card & progress bar screenshot
│   └── lime_explanation.png                      # Dark-mode LIME panel screenshot
├── requirements.txt                              # Shared Python dependencies
├── LICENSE                                       # MIT License
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python 3.8 or newer** (Python 3.10–3.12 recommended) and `pip`. Using a virtual environment keeps the pinned `scikit-learn==1.6.1` and CatBoost/LIME versions isolated from other projects on your machine.
* **No API key or database is required** to run the recommended monolithic edition (`Not_API/`), because every required model artifact is committed directly inside `Maternal-Health-Risk-Model/`.

### 🛠️ Run Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/Maternal-Health-Risk-Streamlit.git
cd Maternal-Health-Risk-Streamlit
```

#### 2. Create and Activate a Virtual Environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Launch Either Edition

**Option A — Monolithic In-Process App (Recommended):**
```bash
streamlit run Not_API/streamlit_app.py
```
Because `Not_API/function.py` resolves `Maternal-Health-Risk-Model/` relative to its own file path, this also works cleanly if you first run `cd Not_API` and then `streamlit run streamlit_app.py`.

**Option B — Microservice Client App (Demo / Error-Handling Reference):**
```bash
streamlit run Use_API/streamlit_app.py
```
Note that this client points to the legacy FastAPI backend URL (`https://silvio0-maternal-health-api.hf.space`), which is currently inactive (`HTTP 404`), so submitting the form will display the client's API error handler unless you swap `MATERNAL_HEALTH_RISK_BASE_URL` to a live compatible server.

---

## 🛠️ Troubleshooting

| Symptom | Likely Cause | How to Fix |
| :--- | :--- | :--- |
| `FileNotFoundError` for `.joblib` or `.npy` | Repository was cloned partially or `Maternal-Health-Risk-Model/` was moved | Confirm all 3 files exist inside `Maternal-Health-Risk-Model/` |
| `AttributeError` / unpickling error on startup | Installed `scikit-learn` version does not match `1.6.1` | Reinstall inside a fresh venv with `pip install -r requirements.txt` |
| `[NETWORK ERROR]` or `404` in `Use_API/` | Default remote FastAPI Space is inactive | Use `Not_API/` for live inference, or point `MATERNAL_HEALTH_RISK_BASE_URL` to your own running API |
| LIME panel takes a few seconds to appear | Local perturbation sampling runs on CPU after prediction | Normal behavior on free hosting; wait for the spinner to finish |

---

## 💪 Strengths
* **Clean architectural comparison.** Keeping both monolithic and microservice frontends in one repository makes it straightforward to compare trade-offs in code structure, latency, dependency footprint, and error handling without digging across unrelated projects.
* **Resilient error routing.** Rather than wrapping everything in a generic `try/except`, both editions classify exceptions into specific failure categories (`DATA`, `MODEL`, `LIME`, `API`, `NETWORK`, `TIMEOUT`) and stop execution cleanly with actionable messages.
* **Zero-setup local reproducibility.** Bundling `best_hp_model.joblib`, `feature_names.joblib`, and `lime_training_data.npy` inside the repository allows anyone to clone and run live CatBoost predictions with LIME explanations in minutes without downloading external datasets or configuring credentials.

---

## ⚠️ System Limitations
* **Inactive remote backend for `Use_API/`.** The legacy Hugging Face Space referenced by `Use_API/streamlit_app.py` (`silvio0-maternal-health-api.hf.space`) currently returns `HTTP 404`. That edition remains in the repository as an architectural and client-side error-handling reference while `Not_API/` serves the working live deployment.
* **Code duplication across editions.** UI styling, form validation ranges, progress bars, and LIME dark-mode CSS overrides are duplicated between `Not_API/streamlit_app.py` and `Use_API/streamlit_app.py`, meaning visual updates must currently be applied twice.
* **Single-patient inference only.** Both apps evaluate one manual form submission at a time (`N=1`) and do not support batch CSV uploads or report exports for clinic-scale screening lists.
* **Sequential LIME execution.** Generating LIME explanations runs only after prediction finishes (and triggers a second HTTP call in `Use_API/`), increasing end-to-end wait time for each submission.
* **Mid Risk overlap & small dataset.** The underlying model was trained on 452 cleaned rows from rural Bangladesh and achieves a lower F1-score (~`0.29`) on the overlapping **Mid Risk** tier. Its probability scores should never be treated as calibrated clinical risk estimates for general populations.
* **No authentication or audit logging.** Designed strictly as an educational portfolio showcase, the application does not include user accounts, rate limiting, or encrypted storage of patient assessments.

---

## 🚀 Future Work
* **Extract shared UI components** into a common helper module imported by both `Not_API/` and `Use_API/` to eliminate duplicated CSS, form inputs, and result-card rendering.
* **Redeploy or containerize the FastAPI backend** (for example via Docker on a persistent host) and point `MATERNAL_HEALTH_RISK_BASE_URL` to an environment variable so `Use_API/` can run live alongside `Not_API/`.
* **Add batch CSV screening and export** so multiple patient records can be evaluated and downloaded in a single run.
* **Compare LIME against SHAP** on the same patient profiles to check explanation stability, especially on borderline **Mid Risk** predictions.
* **Add automated smoke tests** verifying artifact loading, prediction output shapes, and HTML generation across repository updates.

---

## ✅ Conclusion
**Maternal Health Risk Predictor** demonstrates how a clinical tabular classifier can be paired with transparent local explanations and delivered through two contrasting software architectures—an in-process Streamlit monolith and a decoupled FastAPI REST client. By shipping working local artifacts for the monolithic edition alongside honest documentation of the inactive legacy API and **Mid Risk** modeling limits, the repository stays practical to run, transparent to review, and straightforward to extend.

---

## 📄 License
This project is licensed under the **MIT License**, which allows you to use, copy, modify, and share the code as long as the copyright notice and the license text are kept with it. The software is provided without any warranty. See the [LICENSE](LICENSE) file for the full terms, which are the authoritative version.

---
**Author:** [Silvio Christian, Joe](https://github.com/viochris)

*"Bridging modern software design patterns with interpretable clinical machine learning."*
