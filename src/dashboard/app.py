"""Streamlit dashboard for the Credit Card Fraud Detection system.

Pages
-----
- Overview            : project summary and key indicators.
- Fraud Statistics    : class balance and headline numbers.
- Dataset Visualisations : distributions and correlations.
- Model Performance   : metrics table and saved evaluation figures.
- Live Prediction     : interactive scoring form.

Run with::

    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.inference.predictor import RAW_INPUT_COLUMNS, FraudPredictor
from src.preprocessing.data_loader import load_data
from src.utils.config import settings

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_metadata() -> Optional[dict]:
    if settings.metadata_path.exists():
        return json.loads(settings.metadata_path.read_text())
    return None


@st.cache_data(show_spinner=False)
def load_dataset() -> Optional[pd.DataFrame]:
    try:
        return load_data()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_predictor() -> Optional[FraudPredictor]:
    try:
        return FraudPredictor().load()
    except FileNotFoundError:
        return None


metadata = load_metadata()
df = load_dataset()

# --------------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------------- #
st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Fraud Statistics",
        "Dataset Visualisations",
        "Model Performance",
        "Live Prediction",
    ],
)
if metadata:
    st.sidebar.success(
        f"Model: {metadata.get('best_model', 'n/a')}\n\n"
        f"Version: {metadata.get('version', 'n/a')}"
    )
else:
    st.sidebar.warning("No trained model found. Run `python main.py train`.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    st.title("Credit Card Fraud Detection")
    st.markdown(
        """
        An end-to-end machine-learning system that flags fraudulent
        credit-card transactions in real time. It compares Logistic Regression,
        Random Forest and XGBoost, handles severe class imbalance with SMOTE and
        cost-sensitive learning, and serves predictions through a REST API and
        this dashboard.
        """
    )
    col1, col2, col3 = st.columns(3)
    if df is not None:
        frauds = int(df[settings.target_column].sum())
        col1.metric("Transactions", f"{len(df):,}")
        col2.metric("Fraudulent", f"{frauds:,}")
        col3.metric("Fraud rate", f"{100 * frauds / len(df):.3f}%")
    else:
        st.info("Load a dataset to see headline statistics.")

    if metadata:
        st.subheader("Best model metrics")
        st.json(metadata.get("best_model_metrics", {}))


def page_fraud_statistics() -> None:
    st.title("Fraud Statistics")
    if df is None:
        st.info("No dataset available.")
        return
    counts = df[settings.target_column].value_counts().sort_index()
    counts.index = ["Genuine", "Fraud"]
    st.bar_chart(counts)
    st.write("Class counts:")
    st.dataframe(counts.rename("count"))

    if "Amount" in df.columns:
        st.subheader("Amount by class")
        st.dataframe(
            df.groupby(settings.target_column)["Amount"]
            .describe()
            .rename(index={0: "Genuine", 1: "Fraud"})
        )


def page_dataset_visualisations() -> None:
    st.title("Dataset Visualisations")
    if df is None:
        st.info("No dataset available.")
        return

    st.subheader("Transaction amount distribution")
    amount_clipped = df["Amount"].clip(upper=df["Amount"].quantile(0.99))
    hist = np.histogram(amount_clipped, bins=50)
    hist_df = pd.DataFrame({"count": hist[0]}, index=np.round(hist[1][:-1], 2))
    st.bar_chart(hist_df)

    st.subheader("Feature correlation with target")
    numeric = df.select_dtypes(include="number")
    corr = (
        numeric.corr()[settings.target_column]
        .drop(settings.target_column)
        .sort_values(key=abs, ascending=False)
        .head(15)
    )
    st.bar_chart(corr)


def page_model_performance() -> None:
    st.title("Model Performance")
    if not metadata:
        st.info("Train a model to view performance.")
        return

    st.subheader("Per-model metrics")
    per_model = metadata.get("metrics_per_model", {})
    if per_model:
        table = pd.DataFrame(per_model).T[
            ["precision", "recall", "f1", "roc_auc", "pr_auc"]
        ]
        st.dataframe(table.style.format("{:.4f}"))

    st.subheader("Evaluation figures")
    figures = metadata.get("figures", {})
    cols = st.columns(2)
    idx = 0
    for name, path in figures.items():
        if path and Path(path).exists():
            cols[idx % 2].image(path, caption=name.replace("_", " ").title())
            idx += 1
    if idx == 0:
        st.info("No figures found. They are generated during training.")


def page_live_prediction() -> None:
    st.title("Live Prediction")
    predictor = load_predictor()
    if predictor is None:
        st.warning("No trained model available. Run `python main.py train` first.")
        return

    st.markdown("Enter transaction details and score it against the model.")
    defaults = {col: 0.0 for col in RAW_INPUT_COLUMNS}
    if df is not None:
        sample = df.drop(columns=[settings.target_column]).iloc[0]
        for col in RAW_INPUT_COLUMNS:
            if col in sample:
                defaults[col] = float(sample[col])

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        time_val = c1.number_input("Time (seconds elapsed)", value=defaults["Time"])
        amount_val = c2.number_input("Amount", value=defaults["Amount"], min_value=0.0)

        st.caption("Anonymised PCA components V1–V28")
        v_values = {}
        v_cols = st.columns(4)
        for i, feature in enumerate(settings.v_features):
            v_values[feature] = v_cols[i % 4].number_input(
                feature, value=defaults[feature], format="%.5f"
            )
        submitted = st.form_submit_button("Predict")

    if submitted:
        transaction = {"Time": time_val, "Amount": amount_val, **v_values}
        result = predictor.predict(transaction)
        prob = result["fraud_probability"]
        st.metric("Fraud probability", f"{prob:.2%}")
        st.progress(min(max(prob, 0.0), 1.0))
        if result["is_fraud"]:
            st.error(f"⚠️ Flagged as FRAUD (threshold {result['threshold']:.2f}).")
        else:
            st.success(f"✅ Looks genuine (threshold {result['threshold']:.2f}).")
        st.json(result)


PAGES = {
    "Overview": page_overview,
    "Fraud Statistics": page_fraud_statistics,
    "Dataset Visualisations": page_dataset_visualisations,
    "Model Performance": page_model_performance,
    "Live Prediction": page_live_prediction,
}

PAGES[page]()
