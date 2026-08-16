"""
Train five classifiers on the UCI Dry Bean Dataset, evaluate them on a
held-out test set, and save models + metrics for the Streamlit app.

Run once:
    python train_models.py
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
DATA_DIR = ROOT / "data"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "Class"

# Official UCI Dry Bean archive (Excel inside zip)
UCI_DRY_BEAN_ZIP = (
    "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
)


def load_dry_bean() -> pd.DataFrame:
    """Download Dry Bean from UCI (id=602) and return a single DataFrame."""
    # Prefer ucimlrepo when the dataset is exposed to Python
    try:
        from ucimlrepo import fetch_ucirepo

        bean = fetch_ucirepo(id=602)
        features = bean.data.features.copy()
        targets = bean.data.targets.copy()
        frame = pd.concat([features, targets], axis=1)
    except Exception:
        # Fallback: download the public zip and read the Excel file
        print("ucimlrepo unavailable for id=602; downloading UCI zip...")
        with urlopen(UCI_DRY_BEAN_ZIP, timeout=120) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            xlsx_name = next(
                n for n in zf.namelist() if n.lower().endswith((".xlsx", ".xls"))
            )
            with zf.open(xlsx_name) as xf:
                frame = pd.read_excel(xf)

    frame.columns = [str(c).strip() for c in frame.columns]
    # Normalize target column name if needed
    if TARGET_COL not in frame.columns:
        for cand in ("class", "Class", "CLASS", "Type", "Variety"):
            if cand in frame.columns:
                frame = frame.rename(columns={cand: TARGET_COL})
                break
    if TARGET_COL not in frame.columns:
        raise ValueError(f"Could not find target column in columns={list(frame.columns)}")
    return frame.dropna().reset_index(drop=True)


def analyze_dataset(frame: pd.DataFrame) -> dict:
    """Summarize dataset quality and class balance before training."""
    feature_cols = [c for c in frame.columns if c != TARGET_COL]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(frame[c])]
    summary = {
        "n_rows": int(len(frame)),
        "n_features": int(len(feature_cols)),
        "numeric_features": numeric_cols,
        "missing_values": {
            col: int(frame[col].isna().sum())
            for col in feature_cols
            if frame[col].isna().sum() > 0
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_distribution": frame[TARGET_COL].astype(str).value_counts().sort_index().to_dict(),
        "feature_summary": {
            col: {
                "mean": round(float(frame[col].mean()), 4),
                "std": round(float(frame[col].std(ddof=0)), 4),
                "min": round(float(frame[col].min()), 4),
                "max": round(float(frame[col].max()), 4),
            }
            for col in numeric_cols
        },
    }
    return summary


def plot_class_distribution(frame: pd.DataFrame, output_path: str | Path | None = None) -> Path:
    """Save a bar chart for the target-class distribution."""
    if output_path is None:
        output_path = DATA_DIR / "class_distribution.png"
    output_path = Path(output_path)

    counts = frame[TARGET_COL].astype(str).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(counts.index, counts.values, color="steelblue")
    ax.set_title("Dry Bean Class Distribution")
    ax.set_xlabel("Bean Class")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def prepare_training_data(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Clean, encode, and split the bean dataset for model training."""
    clean_frame = frame.copy()
    clean_frame = clean_frame.drop_duplicates().reset_index(drop=True)
    feature_cols = [c for c in clean_frame.columns if c != TARGET_COL]

    X = clean_frame[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    y_raw = clean_frame[TARGET_COL].astype(str)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, feature_cols


def build_models() -> dict[str, Pipeline]:
    """Return named sklearn Pipelines with imputing + scaling + classifier."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE,
                        max_depth=12,
                    ),
                ),
            ]
        ),
        "kNN": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
        "Random Forest (Ensemble)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model, X_test, y_test, label_encoder: LabelEncoder) -> dict:
    """Compute Accuracy, AUC, Precision, Recall, F1, MCC on the test set."""
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    # Multi-class AUC (one-vs-rest, weighted)
    auc = roc_auc_score(
        y_test,
        proba,
        multi_class="ovr",
        average="weighted",
        labels=list(range(len(label_encoder.classes_))),
    )

    return {
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "AUC": round(float(auc), 4),
        "Precision": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "Recall": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "F1": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "MCC": round(float(matthews_corrcoef(y_test, y_pred)), 4),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=list(label_encoder.classes_),
            zero_division=0,
        ),
    }


def file_slug(model_name: str) -> str:
    mapping = {
        "Logistic Regression": "logistic_regression",
        "Decision Tree": "decision_tree",
        "kNN": "knn",
        "Naive Bayes": "naive_bayes",
        "Random Forest (Ensemble)": "random_forest",
    }
    return mapping[model_name]


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading UCI Dry Bean Dataset (id=602)...")
    df = load_dry_bean()
    print(f"Loaded shape: {df.shape}")

    data_analysis = analyze_dataset(df)
    print("Data analysis summary:")
    print(f"- rows={data_analysis['n_rows']}, features={data_analysis['n_features']}")
    print(f"- missing values={data_analysis['missing_values']}")
    print(f"- duplicate rows={data_analysis['duplicate_rows']}")
    print(f"- class distribution={data_analysis['class_distribution']}")

    plot_path = plot_class_distribution(df, DATA_DIR / "class_distribution.png")
    print(f"Saved class-distribution plot -> {plot_path}")

    X_train, X_test, y_train, y_test, feature_cols = prepare_training_data(df)

    label_encoder = LabelEncoder()
    label_encoder.fit(df[TARGET_COL].astype(str))

    # Persist full raw frame for reference + test CSV for Streamlit / submission
    df.to_csv(DATA_DIR / "dry_bean_full.csv", index=False)
    test_frame = X_test.copy()
    test_frame[TARGET_COL] = label_encoder.inverse_transform(y_test)
    test_path = ROOT / "test_data.csv"
    test_frame.to_csv(test_path, index=False)
    print(f"Wrote test data -> {test_path} ({len(test_frame)} rows)")

    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    joblib.dump(feature_cols, MODEL_DIR / "feature_columns.joblib")

    metrics: dict[str, dict] = {}
    models = build_models()

    for name, pipeline in models.items():
        print(f"Training: {name} ...")
        pipeline.fit(X_train, y_train)
        result = evaluate_model(pipeline, X_test, y_test, label_encoder)
        metrics[name] = {
            k: v for k, v in result.items() if k != "classification_report"
        }
        metrics[name]["_classification_report"] = result["classification_report"]

        out = MODEL_DIR / f"{file_slug(name)}.joblib"
        joblib.dump(pipeline, out)
        print(f"  saved {out.name} | Acc={metrics[name]['Accuracy']} AUC={metrics[name]['AUC']}")

    # Scaler is already inside LR/kNN/NB pipelines; keep a note file for repo layout
    meta = {
        "dataset": "UCI Dry Bean Dataset (id=602)",
        "n_features": len(feature_cols),
        "n_instances": int(len(df)),
        "n_classes": int(len(label_encoder.classes_)),
        "classes": list(label_encoder.classes_),
        "feature_columns": feature_cols,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "target_column": TARGET_COL,
        "data_analysis": data_analysis,
        "preprocessing": {
            "missing_values_strategy": "median imputation per feature",
            "duplicate_rows_removed": True,
            "feature_encoding": "label encoding for target",
        },
    }
    with open(MODEL_DIR / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Comparison table (test set) ===")
    header = f"{'ML Model Name':<28} {'Accuracy':>9} {'AUC':>8} {'Precision':>10} {'Recall':>8} {'F1':>8} {'MCC':>8}"
    print(header)
    for name, m in metrics.items():
        print(
            f"{name:<28} {m['Accuracy']:>9.4f} {m['AUC']:>8.4f} "
            f"{m['Precision']:>10.4f} {m['Recall']:>8.4f} {m['F1']:>8.4f} {m['MCC']:>8.4f}"
        )
    print("\nDone. Models and metrics saved under model/")


if __name__ == "__main__":
    main()
