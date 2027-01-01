# 🩺 Maternal Health Risk Predictor | Dual-Architecture Streamlit & LIME XAI

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Client-009688?style=flat&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-yellowgreen?style=flat)
![LIME](https://img.shields.io/badge/XAI-LIME-purple?style=flat)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://maternal-health-risk-app-no-api.streamlit.app/)

## 📌 Overview

**Maternal Health Risk Predictor** is an interactive clinical risk-triage web application that estimates pregnancy-related health risk across three categories (**Low Risk**, **Mid Risk**, and **High Risk**) from six routine physiological vital signs. It is designed both for people who want to test how an explainable tabular machine learning model reacts to clinical measurements and for engineers who want to inspect how the very same model behaves when shipped under two different software architectures. Every prediction is returned together with class-wise probability percentages, visual progress bars, and an embedded **LIME** explanation so that the reasoning behind each assessment stays visible instead of hidden inside a black box.

What makes this repository unusual is that it contains **two parallel Streamlit frontends** sharing the same form, styling, validation boundaries, and trained CatBoost pipeline. The **Monolithic In-Process Edition** (`Not_API/`) loads the serialized model artifacts directly into Python memory and performs preprocessing, inference, and LIME generation locally with zero network round-trips. The **Decoupled Microservice Client** (`Use_API/`) contains no model files at all; instead, it packages the six vital signs into a form-encoded HTTP payload and sends sequential `POST /predict` and `POST /explain` requests to a remote FastAPI backend service.

Because both editions sit side by side in a single repository with nearly identical user interfaces, a reviewer can compare their architecture, dependency footprint, latency behavior, and exception-handling strategies directly in code. The monolithic edition runs entirely from the artifacts committed in `Maternal-Health-Risk-Model/`, meaning there are no external keys, databases, or paid APIs required to run it locally or try the hosted version in a browser.

### 🔗 Live Deployments
* **Monolithic Direct Application (Fully Functional):** [maternal-health-risk-app-no-api.streamlit.app](https://maternal-health-risk-app-no-api.streamlit.app/): this hosted version executes preprocessing, CatBoost inference, and LIME explanations directly inside the Streamlit process using `Not_API/function.py` and the local artifacts in `Maternal-Health-Risk-Model/`. Nothing needs to be installed, and you can adjust any of the six vital signs repeatedly to observe how both the predicted tier and the LIME feature weights shift.
* **API-Consumer Client Application (Demonstration Only):** [maternal-health-risk-app-use-api.streamlit.app](https://maternal-health-risk-app-use-api.streamlit.app/): this hosted version uses a **placeholder/example backend URL** (`https://silvio0-maternal-health-api.hf.space`, not an active hosted server, returns `HTTP 404`) showing where you would insert your own live FastAPI URL. Submitting the form on this variant intentionally surfaces the client's structured `[API Error]` / `[NETWORK ERROR]` handling, illustrating how a decoupled frontend fails safely when an upstream service is unavailable.

> ⚠️ **Medical Disclaimer:** This project is built strictly for educational, architectural, and portfolio demonstration purposes. Its model was trained on a small historical dataset of 452 cleaned records from rural Bangladesh and is **not** a medical device. It must never be used to diagnose, screen, prescribe, or replace consultation with a qualified healthcare professional, midwife, or obstetrician.

---

## ✨ Key Features

* 🏗️ **Side-by-side dual architecture.** Both `Not_API/` and `Use_API/` present the exact same clinical input form, dark-mode hero header, result card, progress bars, and LIME panel layout while executing completely different backends under the hood. Reading the two folders next to each other makes the practical trade-offs between monolithic and decoupled microservice deployments concrete, covering artifact caching, timeout configuration, HTTP payload validation, and network failure modes without requiring you to jump across separate repositories.
* 🩺 **Three-tier maternal risk triage.** Classifies six physiological measurements into **Low Risk**, **Mid Risk**, or **High Risk** using a hyperparameter-tuned CatBoost pipeline. Alongside the winning tier label, the dashboard renders exact rounded percentages for every class and three horizontal `st.progress` bars. Showing the full distribution rather than only the top label helps a reader distinguish a decisive prediction from a borderline case where two risk tiers sit close together.
* 🧠 **Embedded dark-mode LIME explanations.** After every prediction, `LimeTabularExplainer` estimates which vital signs, shown in their original units, pushed the specific patient record toward or away from each of the three risk classes. The generated HTML/SVG chart is wrapped inside a custom dark-themed container (`components.html(..., height=850, scrolling=True)`) with CSS overrides that brighten SVG text, table borders, and labels so the explanation remains legible against the dashboard palette.
* 🛡️ **Structured, category-specific error routing.** Instead of letting Python dump raw tracebacks onto the screen, both editions classify runtime failures into explicit categories (`DATA ERROR`, `MODEL ERROR`, `LIME ERROR`, `API ERROR`, `NETWORK ERROR`, `TIMEOUT ERROR`, `PAYLOAD ERROR`, and `SYSTEM ERROR`) before halting cleanly via `st.stop()`. Every alert includes the exception type and a short explanation so a developer or reviewer immediately knows which layer failed and why.
* ⚡ **Cached local loading & portable artifact paths.** In `Not_API/function.py`, `@st.cache_resource` ensures `best_hp_model.joblib`, `lime_training_data.npy`, and `feature_names.joblib` are read from disk only once per server process rather than reloaded on every user interaction. Artifact paths are constructed dynamically via `Path(__file__).resolve().parent.parent / "Maternal-Health-Risk-Model"`, so the monolithic app launches reliably whether invoked from the repository root or from inside the `Not_API/` directory.
* 📝 **Batched form submission with range guards.** Wrapping all six physiological inputs inside `st.form("maternal_health_form")` prevents Streamlit from triggering unnecessary reruns or repeated network calls while a user adjusts individual sliders and number fields. Every input also enforces physiological minimum and maximum bounds matching the training dataset, preventing impossible typos such as negative blood pressure or zero heart rate from silently reaching the model.

---

## 🎯 Context & Problem Statement

Pregnancy-related complications such as preeclampsia, gestational hypertension, and elevated blood glucose often emerge gradually through subtle shifts across routine vital signs before escalating into acute medical emergencies. In well-staffed urban hospitals, continuous monitoring and specialist review catch many of these changes early. In rural or resource-constrained clinics, however, frontline staff frequently manage high patient loads with limited equipment and time, which makes fast, consistent first-pass risk triage genuinely valuable as a decision-support aid.

At the same time, simply training a classifier inside a notebook rarely solves the real deployment problem. Two obstacles appear as soon as a predictive model moves closer to actual users. First, clinicians and reviewers are understandably reluctant to trust a "High Risk" label when the system provides zero explanation of which measurements drove that warning. Second, engineering teams have to decide how to package and serve both the model and its explainability step, balancing the simplicity and speed of an in-process monolith against the isolation, reusability, and added network complexity of a FastAPI microservice.

| Question | Does This Project Answer It? | How |
| :--- | :--- | :--- |
| **Which risk tier does a patient profile match in this dataset?** | Yes, for the UCI dataset | 3-class tuned CatBoost pipeline trained on 6 routine vital signs |
| **Which vital signs pushed a single prediction up or down?** | Yes, as a local approximation | `LimeTabularExplainer` renders class-level feature weights for every submission |
| **How do monolith and microservice deployments differ in code?** | Yes, side by side | Identical Streamlit UI backed by `Not_API/` (in-process) vs. `Use_API/` (REST client) |
| **Is a predicted "High Risk" label a clinical diagnosis?** | No | Requires examination, lab work, and judgment from a qualified medical professional |
| **Does the model generalize across all countries and clinics?** | Not established | Trained on 452 cleaned rows from rural Bangladesh; external validation is still needed |

---

## 🤔 Why This Project Was Built

This project was created to bridge two skills that are often practiced in isolation: **interpretable tabular machine learning** and **production-minded deployment architecture**. Many portfolio projects stop once a notebook prints an accuracy table, leaving the trained model unusable to anyone who does not write Python. Turning the serialized pipeline into a clean browser form makes the model immediately interactive, testable, and open to scrutiny.

Building both `Not_API/` and `Use_API/` inside one repository was a deliberate learning exercise as well. Running inference locally is effortless for a single Streamlit app, yet real teams frequently need to expose a trained model over HTTP so web apps, mobile apps, and internal dashboards can share one versioned service. Implementing both patterns over the exact same model inputs makes those trade-offs concrete, showing how fast local RAM caching feels compared with sequential `/predict` and `/explain` HTTP calls, and how much extra timeout, JSON parsing, and connection error handling a REST client requires once a remote server sits between the UI and the model.

---

## 💡 What It Solves and Why

| Need | How Far It Is Met | How the App Handles It | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Turning six vital signs into a readable triage output** | Met for this dataset | Result card displays predicted tier, percentages, and 3 progress bars | Gives immediate clarity while keeping borderline uncertainty visible |
| **Explaining why a specific prediction occurred** | Met (local approximation) | Embedded dark-mode LIME panel below the prediction card | Shows which measurements pushed the model toward each risk tier instead of showing only a label |
| **Comparing monolithic vs. decoupled architectures** | Met | Two parallel folders (`Not_API/` and `Use_API/`) over identical inputs | Highlights real differences in dependencies, latency, caching, and failure modes |
| **Keeping UI usable when files or servers fail** | Met | Structured exception handlers route every failure to a clear alert | Prevents raw Python tracebacks and handles unreachable APIs safely |
| **Running screening across hundreds of patients at once** | Not met | Single-patient manual form only (`N=1`) | Batch CSV upload and export are left as future work |
| **Providing clinical diagnosis or real-time monitoring** | Not met | Outside the scope of this educational demonstration | Clinical decisions require qualified medical professionals and validated devices |

In short, the repository lowers the barrier to inspecting both a clinical tabular classifier and its deployment architecture. It demonstrates the full mechanics of safe artifact loading, form-batched inference, local explainability, and REST client resilience, while staying completely transparent about the modeling and hosting limitations that separate a portfolio showcase from a production healthcare tool.

---

## 🧭 Features in Detail

### 📝 Clinical Metrics Form
The entire data-entry experience sits inside a single two-column `st.form("maternal_health_form")` block. Placing all six inputs inside a form guarantees that editing age, blood pressure, or blood glucose never triggers an accidental rerun, redundant local computation, or premature HTTP request. Every field ships with a sensible default baseline value and explicit `min_value` / `max_value` bounds mirroring the training range so visitors can submit immediately on first load or systematically tweak one vital sign at a time to test model sensitivity.

### 🔮 Prediction Card & Probability Progress Bars
After submission, the dashboard renders a styled dark-mode card with a cyan left accent border showing the uppercase predicted class (`LOW RISK`, `MID RISK`, or `HIGH RISK`), a single-line percentage breakdown across all three tiers, and the highest probability labeled as **Model Confidence Score**. Directly underneath the card, three `st.progress` bars plot the raw float probabilities for Low, Mid, and High risk on a shared `0%–100%` scale. Displaying both the card and the bars ensures that a `52%` vs. `46%` borderline prediction looks visually different from a decisive `91%` vs. `6%` prediction.

### 🧠 Dark-Mode LIME Decision Breakdown
Once inference succeeds, the app generates a **LIME (Local Interpretable Model-agnostic Explanations)** report for that exact patient row. Because LIME's default HTML output uses dark text and white backgrounds that clash with a dark dashboard, both editions wrap the returned HTML inside a custom container with targeted CSS overrides (`svg text`, `table`, `.lime-table th, .lime-table td`) and render it through `streamlit.components.v1.html(..., height=850, scrolling=True)`. That keeps every feature-contribution bar, weight table, and class probability header crisp and scrollable right inside the app.

### 🔌 Dual-Layer Exception Handling
Both editions treat failure handling as a first-class feature rather than an afterthought. In `Not_API/function.py` and `Not_API/streamlit_app.py`, errors during artifact loading, DataFrame assembly, prediction, and LIME generation are routed by exception class and message keywords (`FileNotFoundError`, `EOFError`, `KeyError`, `TypeError`, `ValueError`, `AttributeError`, `NotFittedError`). In `Use_API/streamlit_app.py`, network-specific errors (`ConnectionError`, `Timeout`, `JSONDecodeError`, non-200 HTTP statuses, and incomplete JSON keys) are caught individually and displayed with clear next steps.

### ⚡ Caching & File-Relative Artifact Resolution
Loading serialized scikit-learn pipelines and NumPy background matrices repeatedly would slow every interaction to a crawl. Decorating `load_models()` with `@st.cache_resource` ensures the three model files are loaded exactly once when the Streamlit server starts and shared across subsequent reruns. Resolving their folder through `Path(__file__).resolve().parent.parent / "Maternal-Health-Risk-Model"` also prevents the classic `FileNotFoundError` that occurs when users launch Streamlit from inside `Not_API/` instead of the repository root.

---

## ⚖️ Dual-Architecture Comparison

| Dimension | Monolithic (`Not_API/`) | Microservice Client (`Use_API/`) |
| :--- | :--- | :--- |
| **Execution model** | Single Python process running Streamlit, CatBoost, and LIME together | Thin Streamlit presentation layer calling an external FastAPI backend |
| **Model artifacts on disk** | Loads 3 files from `Maternal-Health-Risk-Model/` via `@st.cache_resource` | Zero local model files; sends raw input values over HTTP POST |
| **Runtime ML footprint** | Higher RAM/CPU usage inside the Streamlit container | Minimal ML compute inside Streamlit; offloaded to remote API server |
| **Core execution path** | `prepare_data()` → `predict()` → `explain()` inside `Not_API/function.py` | `POST /predict` (`timeout=15s`) → `POST /explain` (`timeout=30s`) |
| **Network dependency** | None after startup; runs fully offline once packages are installed | Requires reachable FastAPI server returning valid JSON & HTML |
| **Failure modes** | Missing/corrupted `.joblib` or `.npy`, scikit-learn version mismatch | DNS failures, connection refused, timeouts, `404`/`502`, malformed JSON |
| **Best suited for** | Rapid prototyping, standalone demos, low-traffic internal tools | Multi-client ecosystems (web + mobile), isolated scaling, versioned APIs |
| **Current live status** | **Fully functional** (`maternal-health-risk-app-no-api.streamlit.app`) | **Demonstration only** (legacy HF Space returns `HTTP 404`) |

---

## 📖 How to Use the App

1. **Open the live monolithic app** (or launch `Not_API/streamlit_app.py` locally) and review the six default baseline vital signs shown in the two-column form. Each input includes a small help tooltip explaining its clinical meaning and unit, so you can quickly distinguish systolic from diastolic blood pressure and notice that body temperature is entered in **Fahrenheit (`°F`)** rather than Celsius.
2. **Adjust the patient metrics** within the enforced physiological ranges and click **Analyze Health Risk**. Nothing is computed while you type, so you can change multiple fields (for example, raising systolic blood pressure and blood glucose together) before sending a single clean request through the pipeline.
3. **Read the prediction card and all three progress bars together.** Check not only the uppercase winning label, but also how close the runner-up tier sits in percentage terms. A prediction where Low Risk is `51%` and High Risk is `44%` carries far more uncertainty than a decisive `90%` result, even though both display one winning label at the top.
4. **Scroll through the AI Decision Breakdown panel** directly below the progress bars to inspect the LIME explanation. Look at which vital signs appear with the longest bars pushing toward or away from each class, and treat those bars as clues about how the *model* reacted to the numbers rather than proof of medical causation.

### 📝 Input Fields Reference

| Field in the App | Unit | Default | Allowed Range | Clinical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **Patient Age** | Years | `25` | `10` – `70` | Maternal age at the time of checkup |
| **Systolic BP** | mmHg | `120` | `70` – `160` | Upper blood pressure when the heart contracts |
| **Diastolic BP** | mmHg | `80` | `49` – `100` | Lower blood pressure when the heart rests |
| **Blood Glucose (`BS`)** | mmol/L | `7.5` | `6.0` – `19.0` | Measured blood sugar concentration |
| **Body Temperature** | °F | `98.6` | `98.0` – `103.0` | Core body temperature measured in degrees Fahrenheit |
| **Heart Rate** | BPM | `75` | `60` – `90` | Resting heart rate in beats per minute |

### 🔍 How to Read the Result Correctly
* **Predicted Risk Level** is the class (`low risk`, `mid risk`, or `high risk`) with the highest estimated probability out of the three outputs returned by `best_hp_model.predict()`. In `Not_API/function.py`, predictions are explicitly flattened via `np.array(y_pred).flatten()` to prevent shape bugs between estimators like CatBoost (which can return 2D arrays) and scikit-learn classifiers (which return 1D arrays).
* **Probability Breakdown & Progress Bars** show how the model distributed `100%` probability across all three classes simultaneously. Remember that these percentages reflect patterns learned from 452 cleaned historical records and have **not** been externally calibrated on a large hospital cohort; they should be read as relative model confidence, not exact clinical odds.
* **Model Confidence Score** equals the probability of whichever risk tier won (`max(y_pred_proba)`). A high confidence score means the model saw strong separation inside its training feature space, not that the label is guaranteed to be medically correct on an unseen patient.

---

## 📊 Quantitative Metrics

Both deployment editions serve the exact same hyperparameter-tuned **3-class CatBoost Classifier** pipeline saved inside `Maternal-Health-Risk-Model/best_hp_model.joblib`, containing two named stages (`Preprocessing` and `Model`). Unlike the separate binary (2-class) triage app in this portfolio, this dashboard keeps all three original target levels (**Low Risk**, **Mid Risk**, and **High Risk**) intact. The full training, model comparison, class-imbalance experiments, and hyperparameter tuning notebook for this 3-class model live in the companion research repository: **[Maternal-Health-Risk-Model-Research](https://github.com/viochris/Maternal-Health-Risk-Model-Research)**.

* **Dataset Source:** This project uses the official **[UCI Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk)** (Dataset ID `863`), which was originally collected from hospitals, community clinics, and maternal healthcare centers in rural Bangladesh through an IoT-based risk monitoring system. The raw table records six routine physiological measurements alongside a three-tier clinical risk label, making it a compact and widely used benchmark for interpretable tabular classification.
* **Total Cleaned Samples:** After inspecting the raw records and removing exact duplicate entries prior to splitting, **`452` unique patient instances** remain for modeling and evaluation. Dropping duplicates before any train/test division is essential on a small clinical dataset because identical patient rows sitting on both sides of the split would artificially inflate accuracy and hide genuine generalization errors.
* **Train / Test Distribution:** The cleaned dataset is divided into **`361` training rows (80%)** and **`91` held-out test rows (20%)**. Keeping a separate held-out split lets the evaluation measure how the tuned 3-class CatBoost pipeline handles unseen vital-sign combinations, though the modest test size (`n=91`) also means every single misclassified patient shifts overall accuracy by more than one percentage point.

| Evaluation Metric | Held-Out Test Score |
| :--- | :---: |
| **Accuracy** | **71.00%** |
| **Macro Precision** | **64.95%** |
| **Macro Recall** | **63.07%** |
| **Macro F1-Score** | **63.13%** |
| **Log Loss** | **0.6586** |

Reporting macro-averaged precision, recall, and F1 alongside overall accuracy is essential here because performance is uneven across the three risk tiers. In particular, the **Mid Risk** class sits squarely between Low Risk and High Risk with substantial overlap in age, blood pressure, and glucose values, resulting in a noticeably lower per-class F1-score (~`0.29`). Treating overall accuracy (`71.00%`) as the sole headline metric would hide that weakness, which is why macro scores and the **Mid Risk** caveat are called out explicitly throughout this repository.

---

## 📷 Screenshots

### 1. Clinical Assessment Form
![Landing Interface](assets/home_ui.png)
*The application opens directly onto the single-page clinical input form with a dark header banner, cyan accent border, and short overview box explaining what the model evaluates. Six vital signs are arranged symmetrically across two columns with realistic baseline values pre-filled, allowing a visitor to run an immediate test prediction or selectively adjust measurements like systolic blood pressure, blood glucose, or body temperature without navigating through extra menus or creating an account.*

### 2. Risk Prediction & Probability Distribution
![Prediction Output](assets/prediction_output.png)
*After clicking Analyze Health Risk, the result card highlights the predicted tier (`LOW RISK`, `MID RISK`, or `HIGH RISK`), the formatted percentage breakdown across all three classes, and the highest probability as the Model Confidence Score. Immediately below the card, three horizontal progress bars visualize the probability spread on a shared scale so borderline assessments between adjacent tiers are easy to spot at a glance.*

### 3. Local Explainability (LIME XAI Panel)
![LIME Explanation](assets/lime_explanation.png)
*The scrollable AI Decision Breakdown panel embeds LIME's interactive tabular explanation inside a custom dark-mode container with targeted CSS overrides for SVG labels, tables, and borders. Rather than showing only a final label, the panel reveals how each physiological measurement, shown in its original unit, pushed the model's probability toward or away from the predicted risk tiers, helping reviewers inspect whether the reasoning aligns with basic clinical intuition.*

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
In `Not_API/function.py`, `explain()` separates the serialized scikit-learn pipeline into `best_model.named_steps["Preprocessing"]` and `best_model.named_steps["Model"]`. The background data in `lime_training_data.npy` is stored in standardized form, so the fitted `Standard Scaler` first inverse-transforms it back into original clinical units. `LimeTabularExplainer` then creates its variations in those units, and a small wrapper called `predict_original` applies the preprocessor again just before `ml_model.predict_proba`. The model therefore receives the same kind of input as during training, while the chart shows readable thresholds. The explanation uses `num_features=10`, covers all three classes, and fixes `random_state=42` for reproducible output.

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

## 🔌 Integrations & What You Need

| Service or Component | Used For | Needed From You |
| :--- | :--- | :--- |
| **Streamlit Community Cloud** | Hosting both live demos (`No-API` and `Use-API`) | Nothing required; open either link directly in a browser |
| **Local Model Artifacts** | Running `Not_API/` offline with zero external services | Already committed inside `Maternal-Health-Risk-Model/` |
| **Legacy FastAPI Space** | Target backend for `Use_API/streamlit_app.py` | Currently inactive (`HTTP 404`); swap URL to point at your own API if desired |
| **GitHub** | Version control for code, artifacts, and screenshots | Git only when cloning to run locally |

No database, user login, payment account, or LLM API key is needed anywhere in this repository. The monolithic edition runs strictly inside Python memory on your machine or on the Streamlit host, and entered values are used purely to return a single prediction without being written to disk or logged to an external database.

---

## 📁 Project Structure

```text
├── Not_API/
│   ├── function.py                               # Cached artifact loader, inference & LIME engine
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
├── requirements.txt                              # Pinned Python dependencies
├── LICENSE                                       # MIT License
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python 3.12 or newer** (the pinned NumPy and SciPy versions do not install on older releases) and `pip`. Creating an isolated virtual environment is strongly recommended because serialized scikit-learn and CatBoost pipelines are sensitive to library version drift, and `requirements.txt` pins exact versions (`scikit-learn==1.6.1`, `catboost==1.2.10`, `joblib==1.6.0`, etc.) to prevent unpickling errors.
* **No API keys or datasets are needed** for running the monolithic application (`Not_API/`). All three model artifacts are already bundled inside `Maternal-Health-Risk-Model/`, so you can launch live predictions immediately after installing dependencies.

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

**Option A: Monolithic In-Process App (Recommended)**
```bash
streamlit run Not_API/streamlit_app.py
```
This opens the dashboard in your browser (typically `http://localhost:8501`). Because `Not_API/function.py` resolves `Maternal-Health-Risk-Model/` relative to its own file path via `Path(__file__).resolve().parent.parent`, the command also works if you first run `cd Not_API` and then `streamlit run streamlit_app.py`.

**Option B: Microservice Client App (Architectural / Error-Handling Demo)**
```bash
streamlit run Use_API/streamlit_app.py
```
Remember that `MATERNAL_HEALTH_RISK_BASE_URL` in `Use_API/streamlit_app.py` is set to a **placeholder/example URL** (`https://silvio0-maternal-health-api.hf.space`, returns `HTTP 404`). Replace that value with your own deployed FastAPI backend URL exposing `/predict` and `/explain` to run live inference; otherwise, submitting the form intentionally demonstrates the client's structured API error handler.

---

## 🛠️ Troubleshooting

| Symptom | Likely Cause | How to Fix |
| :--- | :--- | :--- |
| `FileNotFoundError` for `.joblib` or `.npy` | Repository was cloned partially or `Maternal-Health-Risk-Model/` was renamed | Verify all 3 files exist inside `Maternal-Health-Risk-Model/` |
| `AttributeError` or unpickling error at startup | Installed `scikit-learn` / `catboost` versions differ from training | Recreate a fresh virtual environment and run `pip install -r requirements.txt` |
| `[NETWORK ERROR]` or `404` inside `Use_API/` | Default remote FastAPI Space is inactive (`HTTP 404`) | Run `Not_API/streamlit_app.py` for live inference, or update `MATERNAL_HEALTH_RISK_BASE_URL` |
| LIME panel takes a few seconds to render | Local perturbation sampling executes on CPU after prediction | Normal behavior on CPU-only hosting; wait for the spinner to finish |
| Online demo loads slowly on first visit | Free Streamlit Community Cloud container woke up from sleep | Wait a few seconds for the initial boot and reload if needed |

---

## 💪 Strengths
* **Clear architectural comparison in one repo.** Keeping both a monolithic in-process dashboard (`Not_API/`) and a decoupled REST client (`Use_API/`) over identical clinical inputs makes trade-offs in latency, dependencies, memory usage, and failure handling easy to inspect directly in source code instead of only reading about them abstractly.
* **Resilient, human-readable error routing.** Rather than wrapping execution in a single generic fallback message, both apps classify failures into specific domains (`DATA`, `MODEL`, `LIME`, `API`, `NETWORK`, `TIMEOUT`, `PAYLOAD`) and halt safely with `st.stop()`. This protects users from cryptic tracebacks and simplifies debugging during deployment.
* **Zero-setup local reproducibility.** Committing `best_hp_model.joblib`, `feature_names.joblib`, and `lime_training_data.npy` directly inside the repository lets anyone clone, install requirements, and run live CatBoost inference with LIME explanations in minutes without hunting down external datasets or configuring API secrets.
* **Honest communication of limits.** Both the README and the interface surface probability distributions rather than hiding uncertainty behind a single label, and the README openly calls out the inactive legacy FastAPI backend as well as the weaker per-class F1 on the overlapping **Mid Risk** tier.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Placeholder backend URL for `Use_API/`.** The `MATERNAL_HEALTH_RISK_BASE_URL` value in `Use_API/streamlit_app.py` (`https://silvio0-maternal-health-api.hf.space`) is an example placeholder rather than an actively hosted backend (returns `HTTP 404`). Replace it with your own running FastAPI URL to enable live remote inference; as shipped, that variant serves as an architectural blueprint and error-handling reference while `Not_API/` serves the working live deployment.
* **Code duplication across editions.** Hero CSS, form input definitions, physiological validation bounds, result-card HTML, and LIME dark-mode CSS overrides are maintained independently inside both `Not_API/streamlit_app.py` and `Use_API/streamlit_app.py`. Any future UI update must currently be edited in both files to stay visually consistent.
* **Single-instance inference only (`N=1`).** Both apps evaluate one manually entered patient profile per submission. There is currently no batch CSV upload, automated summary report, or export feature for reviewing multiple records at once.
* **Sequential LIME execution overhead.** Generating LIME explanations runs synchronously only after the prediction call finishes (and triggers a second HTTP request in `Use_API/`). On free CPU-only hosting or slow connections, this sequential step noticeably increases end-to-end wait time.

### 🔬 Runtime & Domain Limitations
* **Class overlap & lower "Mid Risk" F1 (~`0.29`).** The **Mid Risk** tier sits between Low Risk and High Risk with substantial overlap across age, blood pressure, and glucose measurements. Consequently, the model struggles more to separate **Mid Risk** reliably than the two extreme classes, which is reflected in the macro F1-score (`63.13%`) being lower than overall accuracy (`71.00%`).
* **Small, geographically narrow dataset.** Training relies on `452` cleaned records collected from rural healthcare facilities in Bangladesh. Because demographics, baseline nutrition, and clinical measurement practices differ across populations, the model's probabilities should not be generalized to hospitals in other regions without fresh local validation.
* **LIME explains the model, not clinical causality.** LIME builds a local linear approximation around one input row using synthetic perturbations. Its feature weights can vary slightly across setups and show which numbers influenced the *classifier*, never proving what medically caused a patient's symptoms.
* **No authentication, rate limiting, or audit logging.** Because the repository is designed as an educational portfolio showcase, it omits user accounts, role-based access control, request throttling, and persistent storage of clinical assessments.

---

## 💡 Suggestions

### For Users
Use the app to explore how routine vital signs move both the three-class probabilities and the LIME feature weights, never as a medical checkup. Pay close attention to all three progress bars instead of only the top label, especially when **Mid Risk** sits close to **Low Risk** or **High Risk**. Always avoid entering identifiable personal medical information into public demos hosted on shared free infrastructure.

### For Future Development
* **Extract shared UI helpers** into a common module imported by both `Not_API/` and `Use_API/` to eliminate duplicated CSS, form inputs, physiological validation bounds, and result-card rendering. Centralizing those components makes future visual updates faster and prevents subtle drift between the monolithic and microservice dashboards, such as formatting differences between raw floats and percentage strings. It also leaves each entrypoint file shorter and easier to audit for architectural differences alone.
* **Containerize and redeploy the FastAPI backend** (for example via Docker on a persistent host) and read `MATERNAL_HEALTH_RISK_BASE_URL` from an environment variable instead of hardcoding it inside `Use_API/streamlit_app.py`. Restoring a live API backend would allow `Use_API/` to serve real predictions side by side with `Not_API/`, making it possible to benchmark actual end-to-end HTTP latency, cold-start overhead, and memory usage across both deployment patterns.
* **Add batch CSV screening and export** so a reviewer or researcher can upload an entire table of patient profiles, validate all six clinical columns automatically, and download predictions together with class-wise probabilities and risk flags. Supporting batch mode would move the app beyond single-patient demonstrations (`N=1`) and make it much easier to inspect where the model agrees or disagrees with ground-truth labels across a larger cohort.
* **Compare LIME against SHAP explanations** on identical test profiles to evaluate whether both explainability methods agree on the main physiological risk drivers, especially for borderline **Mid Risk** assessments. Because LIME relies on randomized local perturbations that can shift slightly across runs, cross-checking those attributions against TreeSHAP values for CatBoost would provide stronger confidence in which vital signs genuinely dominate each decision.
* **Add automated smoke tests** in CI checking artifact loading, output probability sums, percentage formatting, and LIME HTML rendering across repository updates. Even a compact suite running on a handful of known patient profiles would immediately catch breaking changes after future library upgrades, accidental edits to `Maternal-Health-Risk-Model/`, or subtle regressions in either the monolithic or REST client codepaths.

---

## ✅ Conclusion

**Maternal Health Risk Predictor** illustrates that turning a clinical tabular classifier into a trustworthy software artifact involves far more than maximizing an accuracy number. Pairing a tuned CatBoost pipeline with dark-mode LIME explanations keeps individual predictions open to inspection, while implementing both a monolithic in-process dashboard (`Not_API/`) and a decoupled FastAPI client (`Use_API/`) over identical inputs surfaces the real engineering trade-offs of machine learning deployment.

By bundling working local artifacts for the monolithic edition, resolving paths portably across working directories, pinning dependencies, and documenting both the inactive legacy backend and **Mid Risk** overlap honestly, this repository aims to remain easy to run, straightforward to read, and transparent about where an educational prototype ends and real clinical engineering begins.

---

## 📄 License

This project is licensed under the **MIT License**, which allows you to use, copy, modify, and share the code as long as the copyright notice and the license text are kept with it. The software is provided without any warranty. See the [LICENSE](LICENSE) file for the full terms, which are the authoritative version. The license covers the code in this repository and does not turn the model's outputs into medical advice or confer separate rights over external datasets.

---
**Author:** [Silvio Christian, Joe](https://github.com/viochris)

*"Bridging modern software design patterns with interpretable clinical machine learning."*
