# Dry Bean Multi-Class Classification — ML Assignment 2
Interactive Streamlit app that compares five classical classifiers on the UCI Dry Bean Dataset and lets you score uploaded test CSV files.

---

## a. Problem statement

Agricultural sorting systems need to identify dry bean varieties from geometric measurements of each bean. This project frames that need as a **multi-class classification** problem: given 16 numeric shape features, predict one of seven bean classes (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`).

In the agricultural and food industries, automated sorting and quality control of crops are critical for optimizing market value, ensuring product uniformity, and minimizing human sorting errors. Manual inspection of dry beans is time-consuming, subjective, and prone to inconsistency due to minor visual variations between different cultivars. 

The objective of this project is to develop and deploy an end-to-end machine learning workflow that automatically classifies dry beans into their respective genetic varieties (such as Seker, Barbunya, Horoz, Cali, Dermason, Sira, and Bombay) based on their computer-vision-extracted morphometric features. Using twelve distinct geometric and texture-based characteristics (such as area, perimeter, eccentricity, and roundness), this project evaluates five distinct classification algorithms to identify the most robust model for precise, real-time automated sorting, which is ultimately served through an interactive Streamlit web application.

We train and evaluate five models on the same stratified train/test split, persist the fitted pipelines, and expose them through a Streamlit web application for demonstration and submission.

---

## b. Dataset description and preprocessing

| Item | Detail |
|------|--------|
| Name | **UCI Dry Bean Dataset** |
| Source | [UCI ML Repository — Dry Bean (id=602)](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) |
| Instances | **13,611** rows after cleaning |
| Features | **16** numeric geometry / shape factors |
| Target | `Class` — 7 bean varieties (multi-class) |
| Split | Stratified **80% train / 20% test**, `random_state=42` |
| Test file | [`test_data.csv`](test_data.csv) — **2,709** rows used for metrics and Streamlit demos |

**Feature columns:** Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, Roundness, Compactness, ShapeFactor1, ShapeFactor2, ShapeFactor3, ShapeFactor4.

### Data analysis summary

Before training, the project runs a quick data-quality and class-distribution review:

- 68 duplicate rows were removed
- No missing values were found in the raw numeric features
- The target class distribution is as follows:

| Class | Count |
|-------|-------|
| BARBUNYA | 1,322 |
| BOMBAY | 522 |
| CALI | 1,630 |
| DERMASON | 3,546 |
| HOROZ | 1,928 |
| SEKER | 2,027 |
| SIRA | 2,636 |

### Preprocessing applied

The training pipeline now includes:

- duplicate-row removal
- numeric coercion for feature columns
- median imputation for any missing values
- label encoding for the target column
- stratified train/test splitting

This is stored in the metadata for full traceability.

### Class distribution plot

The class distribution chart is saved to [`data/class_distribution.png`](data/class_distribution.png) and can be used to inspect the target balance before training.

> The image shows the distribution across the seven dry bean classes, with DERMASON and SIRA appearing as the two largest groups in the dataset.

---

## c. GitHub Repository Link

> **GitHub repository:**  
> https://github.com/2025ac05769/Dry-Bean-Variety-Classifier

Repository contents:

```
Dry-Bean-Variety-Classifier/
├── app.py                 # Streamlit frontend
├── train_models.py        # Download data, analyze, preprocess, train, evaluate, save artifacts
├── requirements.txt
├── README.md
├── test_data.csv          # Held-out test set for experiments / upload demos
├── data/
│   └── dry_bean_full.csv # Dataset snapshot used for analysis and reference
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

**Live Streamlit App Link:**  
`https://dry-bean-ml-classifier.streamlit.app`

---

## d. Models used

All models use the same hold-out test set and the same preprocessing workflow. Logistic Regression, kNN, and Gaussian Naive Bayes include `StandardScaler` and median imputation inside a scikit-learn `Pipeline`. Decision Tree and Random Forest also use median imputation before classification. Multi-class **AUC** is **one-vs-rest, weighted**. Precision / Recall / F1 use the **weighted** average.

### Comparison table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|-----|-----------|--------|-----|-----|
| Logistic Regression | 0.9195 | 0.9935 | 0.9201 | 0.9195 | 0.9197 | 0.9028 |
| Decision Tree | 0.9011 | 0.9543 | 0.9013 | 0.9011 | 0.9012 | 0.8804 |
| kNN | 0.9118 | 0.9832 | 0.9123 | 0.9118 | 0.9119 | 0.8933 |
| Naive Bayes | 0.8970 | 0.9899 | 0.8997 | 0.8970 | 0.8972 | 0.8762 |
| Random Forest (Ensemble) | 0.9192 | 0.9919 | 0.9192 | 0.9192 | 0.9191 | 0.9022 |

### Observations on model performance

| ML Model Name | Observation about model performance |
|---------------|-------------------------------------|
| Logistic Regression | Best classifier with : **0.9195 accuracy** and **0.9935 AUC**. It remains the strongest classifier after scaling and median imputation.class boundaries are well captured for this feature set. |
| Decision Tree | About **0.9011 accuracy** and lower AUC (**0.9543**), indicating more variance in class separation than the linear and ensemble models.A single tree overfits local splits and is less calibrated than ensembles or linear models here. |
| kNN | Solid performance at **0.9118 accuracy**, though still a little behind Logistic Regression and Random Forest.Sensitive to local neighborhoods; Scaling helps it perform well.|
| Naive Bayes | Good ranking ability (**0.9899 AUC**) but weaker hard-class boundaries with **0.8970 accuracy**.Feature-independence assumption hurts hard class boundaries (e.g. SIRA vs DERMASON) more than ranking quality. |
| Random Forest (Ensemble) | Very close to the leader, with **0.9192 accuracy** and **0.9022 MCC**. It is a strong benchmark and nearly matches Logistic Regression.Averaging many trees reduces variance versus a single Decision Tree. |
| **Overall Winner for the current dataset split** | **Logistic Regression** — highest Accuracy, AUC, F1, and MCC on the held-out test set. |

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
5. **Dataset analysis visibility** — the app is aligned with the preprocessing and metadata stored from the training script.

---
