"""
Streamlit demo for Dry Bean multi-class classification.

Features required by the assignment:
  - CSV upload (test data)
  - Model selection dropdown
  - Evaluation metrics display
  - Confusion matrix / classification report
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "kNN": "knn.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest.joblib",
}


@st.cache_resource
def load_artifacts():
    metrics_path = MODEL_DIR / "metrics.json"
    meta_path = MODEL_DIR / "dataset_meta.json"
    encoder_path = MODEL_DIR / "label_encoder.joblib"
    features_path = MODEL_DIR / "feature_columns.joblib"

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    encoder = joblib.load(encoder_path)
    feature_cols = joblib.load(features_path)
    models = {
        name: joblib.load(MODEL_DIR / filename)
        for name, filename in MODEL_FILES.items()
    }
    return metrics, meta, encoder, feature_cols, models


def live_metrics(y_true, y_pred, y_proba, n_classes: int) -> dict:
    auc = roc_auc_score(
        y_true,
        y_proba,
        multi_class="ovr",
        average="weighted",
        labels=list(range(n_classes)),
    )
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "AUC": round(float(auc), 4),
        "Precision": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "Recall": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "F1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "MCC": round(float(matthews_corrcoef(y_true, y_pred)), 4),
    }


def plot_confusion(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig


def main():
    st.set_page_config(
        page_title="Dry Bean Classifier — ML Assignment 2",
        page_icon="🫘",
        layout="wide",
    )

    st.title("Dry Bean Variety Classifier")
    st.markdown(
        """
        Upload **test CSV only** (Streamlit free tier has limited capacity),
        choose a trained model, and inspect metrics plus a confusion matrix.
        """
    )

    try:
        saved_metrics, meta, encoder, feature_cols, models = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model files not found. Run `python train_models.py` first "
            "so the `model/` folder is created."
        )
        st.stop()

    with st.sidebar:
        st.header("About the dataset")
        st.write(meta.get("dataset", "UCI Dry Bean"))
        st.write(f"Features: **{meta['n_features']}**")
        st.write(f"Instances (full): **{meta['n_instances']}**")
        st.write(f"Classes: **{meta['n_classes']}**")
        st.caption(", ".join(meta["classes"]))
        
        st.divider()
        st.header("📥 Test Data Download Center")
        st.markdown("Download a test file to check or upload back into the application.")
        
        # Load the base test data from your root folder
        default_csv_path = ROOT / "test_data.csv"
        if default_csv_path.exists():
            base_test_df = pd.read_csv(default_csv_path)
            total_test_rows = len(base_test_df)
            
            # Select Download Strategy Option
            download_option = st.radio(
                "Choose download file type:",
                ["Option 1 — Full Test File", "Option 2 — Smaller Random Sample"]
            )
            
            if download_option == "Option 1 — Full Test File":
                st.caption(f"Complete test set kept aside during training ({total_test_rows} rows). Best when you want the same evaluation used during model comparison.")
                final_download_df = base_test_df
                filename = "full_test_data.csv"
            else:
                st.caption("Creates a new smaller CSV from the full test set. Useful for a quick check or as a short template before uploading.")
                
                # Sample configuration sliders and number inputs
                sample_rows = st.slider("How many rows in the sample?", min_value=20, max_value=total_test_rows, value=280, step=10)
                random_seed = st.number_input("Random seed (controls which rows are picked)", min_value=0, max_value=9999, value=7)
                
                st.markdown(f"""
                **Sample settings right now**
                * Rows: **{sample_rows}**
                * Seed: **{random_seed}**
                * *Same seed keeps the sample reproducible. Change seed to get different rows.*
                """)
                
                # Extract random sample safely
                final_download_df = base_test_df.sample(n=sample_rows, random_state=random_seed).reset_index(drop=True)
                filename = f"sample_test_data_seed_{random_seed}.csv"
            
            # Convert dataframe to CSV string buffer stream for downloading
            csv_buffer = final_download_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="📥 Download Selected CSV",
                data=csv_buffer,
                file_name=filename,
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.error("Base 'test_data.csv' missing from root directory. Download feature disabled.")
            
        st.divider()
        st.markdown(f"Expected feature columns must match training. Target column (optional for scoring): `{meta['target_column']}`.")
        
        st.markdown(f"""
        **Train vs Test Info**
        * **Training:** {meta.get('n_instances', 13611) - total_test_rows if default_csv_path.exists() else 10888} rows (80%) — used only to fit models
        * **Default Evaluation:** {total_test_rows if default_csv_path.exists() else 2723} test rows kept aside during training (`test_data.csv`)
        * **Upload:** Scores the CSV file provided in the uploader widget.
        * *Live metrics and the confusion matrix always use the evaluation file, never the training set.*
        """)

    uploaded = st.file_uploader(
        "Upload test data CSV",
        type=["csv"],
        help="Use the provided test_data.csv or another CSV with the same columns.",
    )

    model_name = st.selectbox("Select classification model", list(MODEL_FILES.keys()))

    # Always show saved benchmark metrics for the chosen model
    st.subheader(f"Saved evaluation metrics — {model_name}")
    m = saved_metrics[model_name]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", m["Accuracy"])
    c2.metric("AUC", m["AUC"])
    c3.metric("Precision", m["Precision"])
    c4.metric("Recall", m["Recall"])
    c5.metric("F1", m["F1"])
    c6.metric("MCC", m["MCC"])

    st.caption(
        "Numbers above are from the fixed stratified hold-out used during training "
        f"(test_size={meta['test_size']}, random_state={meta['random_state']})."
    )

    if uploaded is not None:
        st.success("Using uploaded dataset for evaluation.")
        data = pd.read_csv(uploaded)
    else:
        default_csv_path = ROOT / "test_data.csv"
        if default_csv_path.exists():
            st.info("No file uploaded. Showing evaluation for the default hold-out 'test_data.csv'.")
            data = pd.read_csv(default_csv_path)
        else:
            st.error("Default 'test_data.csv' missing from root directory. Please upload a file to evaluate.")
            st.stop()

    # data = pd.read_csv(uploaded)
    st.write(f"Uploaded shape: **{data.shape[0]}** rows × **{data.shape[1]}** columns")

    missing = [c for c in feature_cols if c not in data.columns]
    if missing:
        st.error(f"CSV is missing required feature columns: {missing}")
        st.stop()

    X = data[feature_cols]
    model = models[model_name]
    preds_enc = model.predict(X)
    proba = model.predict_proba(X)
    preds = encoder.inverse_transform(preds_enc)

    preview = data.copy()
    preview["Predicted_Class"] = preds
    st.subheader("Prediction preview")
    st.dataframe(preview.head(20), use_container_width=True)

    target_col = meta["target_column"]
    if target_col in data.columns:
        y_true_raw = data[target_col].astype(str)
        # Map unknown labels safely
        known = set(encoder.classes_)
        if not set(y_true_raw.unique()).issubset(known):
            st.warning(
                "Some Class labels in the CSV are unknown to the trained encoder. "
                "Those rows are dropped for scoring."
            )
            mask = y_true_raw.isin(known)
            y_true_raw = y_true_raw[mask]
            preds_enc = preds_enc[mask.to_numpy()]
            proba = proba[mask.to_numpy()]
            X = X.loc[mask]

        y_true = encoder.transform(y_true_raw)
        live = live_metrics(y_true, preds_enc, proba, len(encoder.classes_))

        if uploaded is not None:
            st.subheader(f"Live Metrics on Uploaded File — {model_name}")
        else:
            st.subheader(f"Evaluation Metrics on Default Hold-Out Test Set — {model_name}")
        lc = st.columns(6)
        lc[0].metric("Accuracy", live["Accuracy"])
        lc[1].metric("AUC", live["AUC"])
        lc[2].metric("Precision", live["Precision"])
        lc[3].metric("Recall", live["Recall"])
        lc[4].metric("F1", live["F1"])
        lc[5].metric("MCC", live["MCC"])

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            fig = plot_confusion(y_true, preds_enc, list(encoder.classes_))
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader("Classification report")
            report = classification_report(
                y_true,
                preds_enc,
                target_names=list(encoder.classes_),
                zero_division=0,
            )
            st.code(report)
    else:
        st.warning(
            f"No `{target_col}` column found — showing predictions only. "
            "Add the Class column to see confusion matrix and live metrics."
        )
        st.bar_chart(pd.Series(preds).value_counts().rename("count"))


if __name__ == "__main__":
    main()
