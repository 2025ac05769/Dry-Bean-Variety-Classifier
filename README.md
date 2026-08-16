# Dry Bean Multi-Class Classification — ML Assignment 2
Interactive Streamlit app that compares five classical classifiers on the UCI Dry Bean Dataset and lets you score uploaded test CSV files.

---

## a. Problem statement

Agricultural sorting systems need to identify dry bean varieties from geometric measurements of each bean. This project frames that need as a **multi-class classification** problem: given 16 numeric shape features, predict one of seven bean classes (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`).

In the agricultural and food industries, automated sorting and quality control of crops are critical for optimizing market value, ensuring product uniformity, and minimizing human sorting errors. Manual inspection of dry beans is time-consuming, subjective, and prone to inconsistency due to minor visual variations between different cultivars. 

The objective of this project is to develop and deploy an end-to-end machine learning workflow that automatically classifies dry beans into their respective genetic varieties (such as Seker, Barbunya, Horoz, Cali, Dermason, Sira, and Bombay) based on their computer-vision-extracted morphometric features. Using twelve distinct geometric and texture-based characteristics (such as area, perimeter, eccentricity, and roundness), this project evaluates five distinct classification algorithms to identify the most robust model for precise, real-time automated sorting, which is ultimately served through an interactive Streamlit web application.

We train and evaluate five models on the same stratified train/test split, persist the fitted pipelines, and expose them through a Streamlit web application for demonstration and submission.

---

## b. Dataset description

| Item | Detail |
|------|--------|
| Name | **UCI Dry Bean Dataset** |
| Source | [UCI ML Repository — Dry Bean (id=602)](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |
| Instances | **13,611** (≥ 500 required) |
| Features | **16** numeric geometry / shape factors (≥ 12 required) |
| Target | `Class` — 7 bean varieties (multi-class) |
| Split | Stratified **80% train / 20% test**, `random_state=42` |
| Test file | [`test_data.csv`](test_data.csv) — **2,723** rows used for metrics and Streamlit demos |

**Feature columns:** Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, Roundness, Compactness, ShapeFactor1, ShapeFactor2, ShapeFactor3, ShapeFactor4.

---

## c. GitHub Repository Link

> **GitHub repository:**  
> https://github.com/naveen291024/ml-assignment-2

Repository contents:

```
ml-assignment-2/
├── app.py                 # Streamlit frontend
├── train_models.py        # Download data, train, evaluate, save artifacts
├── requirements.txt
├── README.md
├── test_data.csv          # Held-out test set for experiments / upload demos
├── SUBMISSION.md          # Deploy + PDF checklist (how to submit)
└── model/                 # Saved pipelines + metrics.json
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    ├── random_forest.joblib
    ├── label_encoder.joblib
    ├── feature_columns.joblib
    ├── dataset_meta.json
    └── metrics.json
```

**Live Streamlit App Link (replace after deploy):**  
`https://<YOUR-APP-NAME>.streamlit.app`

---

## d. Models used

All models use the same hold-out test set. Logistic Regression, kNN, and Gaussian Naive Bayes include `StandardScaler` inside a scikit-learn `Pipeline`. Decision Tree and Random Forest use raw features. Multi-class **AUC** is **one-vs-rest, weighted**. Precision / Recall / F1 use the **weighted** average.

### Comparison table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|-----|-----------|--------|-----|-----|
| Logistic Regression | 0.9207 | 0.9934 | 0.9215 | 0.9207 | 0.9209 | 0.9042 |
| Decision Tree | 0.8979 | 0.9495 | 0.8983 | 0.8979 | 0.8980 | 0.8766 |
| kNN | 0.9137 | 0.9837 | 0.9144 | 0.9137 | 0.9139 | 0.8956 |
| Naive Bayes | 0.8979 | 0.9902 | 0.9007 | 0.8979 | 0.8981 | 0.8773 |
| Random Forest (Ensemble) | 0.9221 | 0.9920 | 0.9222 | 0.9221 | 0.9221 | 0.9058 |

### Observations on model performance

| ML Model Name | Observation about model performance |
|---------------|-------------------------------------|
| Logistic Regression | Strong linear baseline: ~92% accuracy and the **highest AUC (0.9934)**. After scaling, class boundaries are well captured for this feature set. |
| Decision Tree | Lowest AUC (0.9495) and tied-lowest accuracy (~0.90). A single tree overfits local splits and is less calibrated than ensembles or linear models here. |
| kNN | Competitive (~91.4% accuracy) with high AUC after scaling. Sensitive to local neighborhoods; slightly behind LR / RF overall. |
| Naive Bayes | Same accuracy as the Decision Tree (~0.90) but much stronger AUC (0.9902). Feature-independence assumption hurts hard class boundaries (e.g. SIRA vs DERMASON) more than ranking quality. |
| Random Forest (Ensemble) | **Best accuracy (0.9221)** and **best MCC (0.9058)** with near-top AUC. Averaging many trees reduces variance versus a single Decision Tree. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — highest Accuracy, F1, and MCC on the held-out test set, with AUC nearly matching Logistic Regression. |

---

## How to run locally

```bash
# 1) Create / activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2) Install dependencies
pip install -r requirements.txt

# 3) (Optional) Re-train and regenerate test_data.csv + model/
python train_models.py

# 4) Launch the Streamlit app
streamlit run app.py
```

In the browser: upload `test_data.csv`, pick a model, and review saved metrics, live metrics, confusion matrix, and classification report.

---

## Streamlit app features

1. **CSV upload** — test data only (same schema as training features; include `Class` for scoring).  
2. **Model selection dropdown** — all five trained models.  
3. **Evaluation metrics** — Accuracy, AUC, Precision, Recall, F1, MCC.  
4. **Confusion matrix + classification report** when the uploaded file contains `Class`.

## Streamlit app link : https://dry-bean-ml-classifier.streamlit.app/

---

## Academic note

Train / evaluate on **BITS Virtual Lab** when required by the course, capture **one** screenshot as proof, then deploy from this GitHub repository to Streamlit Community Cloud. See [`SUBMISSION.md`](SUBMISSION.md) for the full checklist.
