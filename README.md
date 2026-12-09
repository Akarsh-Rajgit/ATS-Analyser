# Resume Job-Role Classifier (NLP + Classical ML)

A multi-class text classification system that reads a resume (plain text or PDF) and predicts the most suitable **job category** (e.g., Java Developer, Data Science, HR, DevOps Engineer). It uses **TF-IDF** feature extraction with **Multinomial Naive Bayes** and **Logistic Regression** baselines, and includes a PDF-ingestion inference pipeline built with `pdfplumber`.

> **Notebook:** `Job_pred.ipynb` (Google Colab)
> **Stack:** Python 3.12, pandas, NumPy, scikit-learn, pdfplumber, joblib

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [System Architecture](#3-system-architecture)
4. [Methodology](#4-methodology)
5. [Experiments & Results](#5-experiments--results)
6. [Model Persistence & Inference](#6-model-persistence--inference)
7. [Repository Structure](#7-repository-structure)
8. [Setup & Usage](#8-setup--usage)
9. [Critical Analysis: Limitations & Known Issues](#9-critical-analysis-limitations--known-issues)
10. [Future Improvements](#10-future-improvements)
11. [Interview Talking Points (Q&A)](#11-interview-talking-points-qa)

---

## 1. Problem Statement

Recruiters screen hundreds of resumes per opening. Manually routing each resume to the right domain/team is slow and inconsistent. This project frames the routing step as a **supervised multi-class text classification** problem:

- **Input:** Unstructured resume text (raw string or extracted from a PDF)
- **Output:** One of **25 job categories**
- **Approach:** Bag-of-words style sparse features (TF-IDF) + linear / probabilistic classifiers

---

## 2. Dataset

| Property | Value |
|---|---|
| Rows (resumes) | **962** |
| Columns | `Category` (label), `Resume` (raw text) |
| Number of classes | **25** |
| Source | Loaded via CSV from Google Drive (appears to be the public *Resume Dataset* / `UpdatedResumeDataSet.csv` commonly found on Kaggle) |
| Encoding note | Some rows contain mojibake (e.g., `â¢` for bullet `•`) and `\r\n` characters, which motivated the cleaning step |

**Classes:** Advocate, Arts, Automation Testing, Blockchain, Business Analyst, Civil Engineer, Data Science, Database, DevOps Engineer, DotNet Developer, ETL Developer, Electrical Engineering, HR, Hadoop, Health and fitness, Java Developer, Mechanical Engineer, Network Security Engineer, Operations Manager, PMO, Python Developer, SAP Developer, Sales, Testing, Web Designing.

**Class imbalance:** Mild. In the 193-sample test split, the support ranges from 3 (Advocate, Network Security Engineer) to 16 (Testing), so per-class metrics on small classes are statistically fragile.

---

## 3. System Architecture

```mermaid
flowchart LR
    A[Raw Resume<br/>CSV text / PDF] --> B[PDF Extraction<br/>pdfplumber]
    B --> C[Text Cleaning<br/>lowercase, strip punctuation & digits]
    A --> C
    C --> D[TF-IDF Vectorizer<br/>max_features=7000]
    D --> E1[Multinomial Naive Bayes]
    D --> E2[Logistic Regression]
    E1 --> F[Predicted Job Category]
    E2 --> F
```

---

## 4. Methodology

### 4.1 Text Preprocessing

A custom `clean_text()` function performs:

1. Lowercasing
2. Replacing `\n` and `\r` with spaces
3. Removing all punctuation via `str.translate(str.maketrans('', '', string.punctuation))`
4. Removing all digit characters

```python
import string

def clean_text(text):
    text = text.lower()
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([ch for ch in text if not ch.isdigit()])
    return text

df['cleaned_resume'] = df['Resume'].apply(clean_text)
```

**Design note:** Punctuation removal also strips characters that are meaningful in technical text (`c++` → `c`, `.net` → `net`, `c#` → `c`). See [Limitations](#9-critical-analysis-limitations--known-issues).

### 4.2 Feature Extraction: TF-IDF

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=7000, stop_words='english', ngram_range=(1, 2))
X = tfidf.fit_transform(df['cleaned_resume'])   # shape: (962, 7000)
```

- **TF-IDF** weights a term by its frequency in the document, scaled down by how common it is across all documents. This surfaces discriminative skill terms (e.g., `hadoop`, `sap`, `blockchain`) over generic ones.
- `max_features=7000` caps the vocabulary to the top-7000 terms by corpus frequency, controlling dimensionality and overfitting.
- `ngram_range=(1, 2)` captures bigrams such as `machine learning`, `project management`.
- The output is a **sparse CSR matrix**, memory-efficient for text.

### 4.3 Train/Test Split

- 80/20 split, `random_state=42` for reproducibility → **769 train / 193 test**.
- A later experiment adds `stratify=y` to preserve class proportions in both splits.

### 4.4 Models

| Model | Why it was chosen |
|---|---|
| **Multinomial Naive Bayes** | Fast, strong baseline for word-count / TF-IDF features; assumes conditional independence of features given the class. Trains in milliseconds. |
| **Logistic Regression** (`max_iter=1000`) | Discriminative linear model; handles correlated features better than NB; yields calibrated-ish probabilities; multinomial (softmax) formulation for multi-class. |

`LinearSVC` is imported in the notebook as a candidate but not evaluated.

### 4.5 Evaluation Metrics

`accuracy_score` and `classification_report` (per-class precision, recall, F1, support, plus macro and weighted averages). `confusion_matrix` is imported but not yet visualized.

---

## 5. Experiments & Results

Three experiment configurations were run. All report **99.48% accuracy** (192 / 193 correct, i.e., **1 misclassification**).

| # | Features | Split | Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| 1 | Cleaned text, TF-IDF (1-2 grams, stop-words removed) | Random | Multinomial NB | **0.9948** | 1.00 | 0.99 |
| 2 | Same as #1 | Random | Logistic Regression | **0.9948** | 1.00 | 0.99 |
| 3 | Raw text, TF-IDF (unigrams, stop-words removed), **fit on train only** | **Stratified** | Logistic Regression | **0.9948** | 0.99 | 0.99 |

### Error analysis

- **Experiments 1 and 2:** A single `DevOps Engineer` resume was misclassified (DevOps recall = 0.93 on 14 samples). It was predicted as `PMO`, which lowered PMO precision to 0.88 (7 correct of 8 predicted).
- **Experiment 3:** A single `DevOps Engineer` resume (recall 0.91 on 11 samples) was predicted as `Automation Testing`, lowering that class's precision to 0.83.
- **Insight:** `DevOps Engineer` is the only consistently confusable class, which is plausible because DevOps resumes overlap lexically with testing/automation (CI/CD, Jenkins, scripting) and project-management vocabulary.
- All other 23 classes achieve **precision = recall = F1 = 1.00**.

### Per-class summary (Experiment 1 / 2)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| DevOps Engineer | 1.00 | 0.93 | 0.96 | 14 |
| PMO | 0.88 | 1.00 | 0.93 | 7 |
| All other 23 classes | 1.00 | 1.00 | 1.00 | 3–16 |

> ⚠️ **Read the metrics with caution.** Near-perfect scores on 962 samples usually signal an easy or redundant dataset rather than a production-ready model. See Section 9.

---

## 6. Model Persistence & Inference

### 6.1 Final training and serialization

The notebook retrains a vectorizer and both models on the **full dataset** and persists them with `joblib`:

```python
vectorizer = TfidfVectorizer(max_features=7000)
X = vectorizer.fit_transform(df['Resume'])

nb_model = MultinomialNB().fit(X, df['Category'])
logreg_model = LogisticRegression(max_iter=1000).fit(X, df['Category'])

joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(nb_model, "naive_bayes_resume.pkl")
joblib.dump(logreg_model, "logreg_resume.pkl")
```

A sanity check confirms **feature-dimension consistency** (a classic deployment bug): vectorizer vocabulary size = `nb_model.n_features_in_` = `logreg_model.n_features_in_` = **7000**.

### 6.2 PDF inference pipeline

1. Upload a PDF (Colab `files.upload()`).
2. Extract text page-by-page with `pdfplumber`.
3. Transform with the **same persisted vectorizer** (`.transform`, never `.fit_transform`).
4. Predict with both models.

```python
import joblib, pdfplumber

vectorizer   = joblib.load("tfidf_vectorizer.pkl")
nb_model     = joblib.load("naive_bayes_resume.pkl")
logreg_model = joblib.load("logreg_resume.pkl")

def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text

def predict_role(pdf_path):
    X_new = vectorizer.transform([extract_text(pdf_path)])
    return {
        "naive_bayes": nb_model.predict(X_new)[0],
        "logistic_regression": logreg_model.predict(X_new)[0],
    }

print(predict_role("my_resume.pdf"))
```

**Observed behavior on an unseen real-world resume:** Naive Bayes predicted `Java Developer` while Logistic Regression predicted `HR`. This **model disagreement** is a useful signal (see Section 9.3).

---

## 7. Repository Structure

```
.
├── Job_pred.ipynb              # End-to-end notebook (EDA → training → inference)
├── README.md
├── requirements.txt
├── data/
│   └── UpdatedResumeDataSet.csv   # (not committed if licensing restricts)
└── models/
    ├── tfidf_vectorizer.pkl
    ├── naive_bayes_resume.pkl
    └── logreg_resume.pkl
```

---

## 8. Setup & Usage

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Job_pred.ipynb
```

**`requirements.txt`**

```
numpy
pandas
scikit-learn
pdfplumber
PyPDF2
joblib
jupyter
```

> **Reproducibility:** `.pkl` files are tied to the scikit-learn version used for training. Pin your version (e.g., `scikit-learn==<version used>`) to avoid unpickling warnings or errors.

---

## 9. Critical Analysis: Limitations & Known Issues

Being upfront about these is a strength in an interview. They show an understanding of what *actually* makes an ML system trustworthy.

### 9.1 Possible data leakage in Experiments 1 and 2
The `TfidfVectorizer` was **fit on the entire dataset before the train/test split**. IDF statistics were therefore computed using test documents. The effect is usually small, but the correct pattern is to fit on the training set only (as Experiment 3 does) or wrap everything in a `Pipeline`.

### 9.2 Likely duplicate / near-duplicate resumes
This dataset is widely reported to contain many repeated resumes. If duplicates fall on both sides of the split, accuracy is inflated because the model is effectively "recalling" training samples. **Check:** `df.duplicated(subset='Resume').sum()` and deduplicate before splitting. Grouped splitting would give an honest estimate.

### 9.3 Final models are trained on 100% of the data
The persisted models have **no held-out set**, so the inference result cannot be validated against the earlier test metrics. The disagreement between NB (`Java Developer`) and LR (`HR`) on a real PDF suggests **poor generalization to out-of-distribution resumes** (different formatting, length, and vocabulary than the training corpus).

### 9.4 Train/inference preprocessing mismatch
`clean_text()` is applied in the training experiments but **not** in the persisted vectorizer or the PDF inference path. The final vectorizer is also fit on raw `Resume` text with default settings (no `stop_words`, no n-grams). Preprocessing must be **identical** at train and serve time, ideally enforced via a single `sklearn.pipeline.Pipeline` serialized as one artifact.

### 9.5 Aggressive punctuation stripping
Removing all punctuation destroys tokens like `c++`, `c#`, `.net`, `node.js`. A custom `token_pattern` or a skill-aware tokenizer would preserve these.

### 9.6 Weak evaluation protocol
- Single hold-out split with only 193 samples; one error moves accuracy by ~0.5%.
- No cross-validation, confidence intervals, or confusion-matrix inspection.
- Several classes have support of 3–7, so their 1.00 scores are not statistically meaningful.

### 9.7 Other
- No handling of scanned/image PDFs (`extract_text()` returns `None`, requiring OCR).
- The notebook's resume text may contain PII (names, phone numbers, emails); anonymize before sharing publicly.
- Bias risk: automated resume screening can encode historical biases; this model should assist, not replace, human review.

---

## 10. Future Improvements

| Area | Improvement |
|---|---|
| **Pipeline** | Wrap cleaning + TF-IDF + classifier in a single `Pipeline`; serialize one artifact to remove train/serve skew |
| **Validation** | Deduplicate, use `StratifiedKFold` / `GroupKFold`, report mean ± std; plot confusion matrix |
| **Tuning** | `GridSearchCV` / `RandomizedSearchCV` over `ngram_range`, `max_features`, `min_df`, `C`, `alpha` |
| **Models** | Evaluate `LinearSVC`, `SGDClassifier`, Random Forest, XGBoost / LightGBM |
| **Representations** | Sentence embeddings (e.g., SBERT) or fine-tuned BERT/DistilBERT for semantic understanding |
| **Features** | Skill extraction (spaCy NER / keyword dictionary), section-aware parsing (skills vs. education vs. experience) |
| **Calibration & UX** | Return top-k predictions with probabilities (`predict_proba`); abstain when confidence is below a threshold |
| **Robustness** | OCR fallback (Tesseract) for scanned PDFs; DOCX support |
| **Deployment** | Serve via FastAPI / Streamlit, containerize with Docker, add unit tests and CI |
| **Explainability** | Show top-weighted TF-IDF terms per prediction (LR coefficients, NB log-probabilities, or LIME/SHAP) |

---

## 11. Interview Talking Points (Q&A)

**Q1. Why TF-IDF instead of raw counts?**
Raw counts overweight ubiquitous words. TF-IDF down-weights terms that appear in many documents, so class-specific skill terms dominate the representation.

**Q2. Why did both models hit 99.5%? Is that believable?**
It reflects a strongly separable, small dataset with distinctive vocabulary per category, plus likely duplicates and leakage from fitting TF-IDF before splitting. I would not claim production-level accuracy from this alone; I'd deduplicate, use cross-validation, and test on external resumes.

**Q3. Naive Bayes vs. Logistic Regression: when would each be preferred?**
NB is extremely fast, works with little data, and has few hyperparameters, but its independence assumption makes its probabilities poorly calibrated. LR learns discriminative weights, handles correlated features better, and is easier to regularize and interpret via coefficients.

**Q4. What does `max_features=7000` do and what is the trade-off?**
It keeps the 7000 most frequent terms. Smaller values reduce noise and overfitting but may drop rare, high-signal skills; larger values capture more but increase dimensionality and variance.

**Q5. What is data leakage and where might it appear here?**
Information from the test set influencing training. Here, the vectorizer was fit on all documents before splitting (IDF includes test data), and duplicate resumes may span the split.

**Q6. Why did NB and LR disagree on the uploaded resume?**
The real resume is out-of-distribution relative to the training data. Also, the preprocessing path at inference differs from training. Disagreement is a useful uncertainty signal; in production I'd return calibrated top-k probabilities and flag low-confidence cases.

**Q7. How would you deploy this?**
Combine preprocessing, vectorizer, and model in one `Pipeline`, version it with `joblib`, serve it with FastAPI behind a PDF-upload endpoint, containerize with Docker, and monitor prediction distribution and confidence for drift.

**Q8. Which metric matters most?**
For balanced classes accuracy is acceptable, but I'd track **macro-F1** so small classes count equally, and inspect the **confusion matrix** to find systematic confusions like DevOps vs. Testing/PMO.

**Q9. How would you improve semantic understanding?**
Replace TF-IDF with transformer embeddings, since bag-of-words cannot tell that "CI/CD pipelines" and "Jenkins automation" are related. A fine-tuned BERT-family model or SBERT embeddings feeding a linear classifier is a strong next step.

---
## Author

**Your Name** · [LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
