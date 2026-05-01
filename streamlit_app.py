from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model import FraudDetectionModel
from utils import (
    DatasetConfig,
    create_feature_matrix,
    generate_synthetic_fraud_data,
    prepare_inference_features,
    train_test_data_split,
)

ARTIFACT_PATH = Path("artifacts") / "fraud_detector.joblib"

st.set_page_config(page_title="PulseShield Fraud Intelligence", layout="wide")

PRIMARY = "#ff5a5f"
SECONDARY = "#4f46e5"
DARK_BG = "#07111f"
CARD_BG = "rgba(255,255,255,0.05)"
TEXT = "#f4f7fb"
MUTED = "#9fb0d6"

st.markdown(
    f"""
    <style>
        .stApp {{
            background:
                radial-gradient(circle at top left, rgba(255,90,95,0.18), transparent 30%),
                radial-gradient(circle at top right, rgba(79,70,229,0.16), transparent 28%),
                linear-gradient(180deg, #08111f 0%, #08192c 100%);
            color: {TEXT};
        }}
        .hero {{
            padding: 1.3rem 1.5rem 1.1rem;
            border-radius: 22px;
            background: linear-gradient(135deg, rgba(255,90,95,0.18), rgba(79,70,229,0.12));
            border: 1px solid rgba(255,255,255,0.10);
            box-shadow: 0 18px 45px rgba(0,0,0,0.28);
            margin-bottom: 1rem;
        }}
        .hero-row {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 0.55rem;
        }}
        .brand-mark {{
            width: 14px;
            height: 14px;
            border-radius: 999px;
            background: linear-gradient(135deg, {PRIMARY}, {SECONDARY});
            box-shadow: 0 0 18px rgba(255,90,95,0.45);
            flex-shrink: 0;
        }}
        .hero-eyebrow {{
            color: {MUTED};
            font-size: 0.82rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            font-weight: 700;
        }}
        .hero h1 {{
            margin: 0;
            color: white;
            font-size: 2.45rem;
            letter-spacing: 0.2px;
            line-height: 1.02;
            background: linear-gradient(90deg, #ffffff 0%, #c7d2fe 36%, #ffd1d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .hero p {{
            margin: 0.55rem 0 0;
            color: {MUTED};
            font-size: 0.96rem;
            max-width: 72ch;
        }}
        .hero-chips {{
            margin-top: 0.9rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }}
        .hero-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 0.75rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.07);
            border: 1px solid rgba(255,255,255,0.10);
            color: #fff;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .card {{
            padding: 1rem 1rem 0.9rem;
            border-radius: 18px;
            background: {CARD_BG};
            border: 1px solid rgba(255,255,255,0.10);
            box-shadow: 0 12px 34px rgba(0,0,0,0.20);
        }}
        .metric-title {{
            color: {MUTED};
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 1.2px;
            margin-bottom: 0.45rem;
        }}
        .metric-value {{
            color: white;
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1;
        }}
        .metric-caption {{
            color: {MUTED};
            font-size: 0.74rem;
            margin-top: 0.35rem;
        }}
        .section-title {{
            color: white;
            font-size: 1.1rem;
            font-weight: 700;
            margin: 0.25rem 0 0.8rem;
        }}
        .subtle {{ color: {MUTED}; font-size: 0.92rem; }}
        .badge {{
            display: inline-block;
            padding: 0.28rem 0.55rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.08);
            color: white;
            font-size: 0.76rem;
            margin-right: 0.5rem;
        }}
        .decision-allow {{ background: linear-gradient(90deg, #0ea5e9, #22c55e); color: white; padding: 0.8rem 1rem; border-radius: 14px; font-weight: 700; }}
        .decision-fraud {{ background: linear-gradient(90deg, #fb7185, #ef4444); color: white; padding: 0.8rem 1rem; border-radius: 14px; font-weight: 700; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-row">
            <span class="brand-mark"></span>
            <span class="hero-eyebrow">Fraud Risk Analytics</span>
        </div>
        <h1>PulseShield Fraud Intelligence</h1>
        <p>Executive-grade fraud monitoring with probability scoring, live threshold tuning, and sharp analytics for fast decision-making.</p>
        <div class="hero-chips">
            <span class="hero-chip">Probability Based</span>
            <span class="hero-chip">Interactive Threshold</span>
            <span class="hero-chip">Visual Insights</span>
            <span class="hero-chip">Production Style UI</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource

def load_model() -> FraudDetectionModel | None:
    if ARTIFACT_PATH.exists():
        try:
            return FraudDetectionModel.load(ARTIFACT_PATH)
        except Exception:
            return None
    return None


@st.cache_data

def train_and_evaluate(n_samples: int = 6000) -> Dict:
    config = DatasetConfig(n_samples=n_samples, random_state=42)
    data = generate_synthetic_fraud_data(config)
    features, target = create_feature_matrix(data)
    X_train, X_test, y_train, y_test = train_test_data_split(features, target, test_size=0.25, random_state=42)

    model = FraudDetectionModel(threshold=0.35, random_state=42)
    model.fit(X_train, y_train)
    results = model.evaluate(X_test, y_test)
    importance = model.feature_importance()

    return {"model": model, "results": results, "importance": importance, "sample_data": data}


def make_confusion_figure(confusion):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    cmap = plt.cm.get_cmap("Oranges")
    image = ax.imshow(confusion, cmap=cmap)
    ax.set_title("Confusion Matrix", color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ALLOW", "FRAUD"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["ALLOW", "FRAUD"])
    ax.tick_params(colors="white")
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            ax.text(j, i, int(confusion[i, j]), ha="center", va="center", color="black", fontsize=12, fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    fig.tight_layout()
    return fig


def make_importance_figure(importance_frame: pd.DataFrame, top_n: int = 12):
    top = importance_frame.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    colors = [PRIMARY if i % 2 == 0 else SECONDARY for i in range(len(top))]
    ax.barh(top["feature"], top["importance"], color=colors)
    ax.set_title("Top Feature Importances", color="white")
    ax.set_xlabel("Importance", color="white")
    ax.tick_params(axis="x", colors="white")
    ax.tick_params(axis="y", colors="white")
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return fig


def make_distribution_figure(data: pd.DataFrame):
    counts = data["is_fraud"].value_counts().reindex([0, 1]).fillna(0)
    labels = ["Legit", "Fraud"]
    colors = [SECONDARY, PRIMARY]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.pie(
        counts,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        pctdistance=0.78,
        textprops={"color": "white", "fontweight": "bold"},
        wedgeprops={"linewidth": 1.3, "edgecolor": "#08111f"},
    )
    ax.set_title("Transaction Class Split", color="white")
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    fig.tight_layout()
    return fig


def make_channel_risk_figure(data: pd.DataFrame):
    channel_stats = (
        data.groupby("channel")["is_fraud"]
        .mean()
        .reindex(["online", "pos", "atm"])
        .fillna(0)
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    bars = ax.bar(channel_stats.index, channel_stats.values, color=[PRIMARY, SECONDARY, "#22c55e"])
    ax.set_ylim(0, max(0.22, float(channel_stats.max()) + 0.05))
    ax.set_ylabel("Fraud Rate", color="white")
    ax.set_title("Fraud Rate by Channel", color="white")
    ax.tick_params(axis="x", colors="white")
    ax.tick_params(axis="y", colors="white")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.005, f"{height:.1%}", ha="center", va="bottom", color="white", fontweight="bold")
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    fig.tight_layout()
    return fig


def sample_to_input_row(example: dict, amount: float, hour: int, channel: str, merchant_category: str,
                        foreign_transaction: int, card_present: int, minutes_since_prev: float,
                        customer_tenure_days: int, credit_utilization: float, merchant_risk: float) -> pd.DataFrame:
    tx = {
        "customer_id": int(example.get("customer_id", 10001)),
        "merchant_id": int(example.get("merchant_id", 2001)),
        "merchant_category": merchant_category,
        "channel": channel,
        "region": example.get("region", "north"),
        "device_type": example.get("device_type", "mobile"),
        "hour": int(hour),
        "day_of_week": int(example.get("day_of_week", 1)),
        "amount": float(amount),
        "customer_tenure_days": int(customer_tenure_days),
        "avg_amount_30d": float(example.get("avg_amount_30d", amount / 4.0)),
        "std_amount_30d": float(example.get("std_amount_30d", amount / 6.0)),
        "txns_24h": int(example.get("txns_24h", 1)),
        "txns_7d": int(example.get("txns_7d", 4)),
        "txns_30d": int(example.get("txns_30d", 12)),
        "minutes_since_prev": float(minutes_since_prev),
        "distance_from_home_km": float(example.get("distance_from_home_km", 5.0)),
        "foreign_transaction": int(foreign_transaction),
        "card_present": int(card_present),
        "is_recurring": int(example.get("is_recurring", 0)),
        "credit_utilization": float(credit_utilization),
        "prior_chargebacks": int(example.get("prior_chargebacks", 0)),
        "merchant_risk": float(merchant_risk),
    }
    return pd.DataFrame([tx])


with st.sidebar:
    st.markdown("### Controls")
    action = st.radio("Mode", ["Load saved model", "Train model"], index=0)
    samples = st.slider("Synthetic samples", 2000, 12000, 6000, step=500)
    st.caption(f"Model artifact: {ARTIFACT_PATH}")
    st.markdown("---")
    st.markdown("### Styling")
    palette = st.selectbox("Accent palette", ["Neon Red", "Royal Indigo", "Sunset"], index=0)
    threshold_override = st.slider("Decision threshold", 0.01, 0.99, 0.35, step=0.01)

model = None
results = None
importance = None
sample_data = None

if action == "Load saved model":
    model = load_model()
    if model is None:
        st.warning("No saved model found. Train it once first.")
    else:
        st.success("Loaded model from artifacts")
        model.threshold = threshold_override
else:
    with st.spinner("Training model and generating visuals..."):
        payload = train_and_evaluate(n_samples=samples)
        model = payload["model"]
        results = payload["results"]
        importance = payload["importance"]
        sample_data = payload["sample_data"]
    model.threshold = threshold_override
    st.success("Training complete and artifacts saved")

if model is not None:
    if results is None:
        fresh = generate_synthetic_fraud_data(DatasetConfig(n_samples=3000, random_state=7))
        feats, targ = create_feature_matrix(fresh)
        X_train, X_test, y_train, y_test = train_test_data_split(feats, targ, test_size=0.25, random_state=42)
        results = model.evaluate(X_test, y_test)
        importance = model.feature_importance()
        sample_data = fresh

    # Landing-page overview charts
    st.markdown("<div class='section-title'>Overview at a Glance</div>", unsafe_allow_html=True)
    overview_left, overview_right = st.columns([0.92, 1.08])
    with overview_left:
        fig_dist = make_distribution_figure(sample_data)
        st.pyplot(fig_dist, use_container_width=True)
    with overview_right:
        fig_channel = make_channel_risk_figure(sample_data)
        st.pyplot(fig_channel, use_container_width=True)

    metrics = results["metrics"]
    cm = results["confusion_matrix"]

    k1, k2, k3, k4 = st.columns(4)
    cards = [
        ("Precision", metrics["precision"], "Higher precision reduces false alarms"),
        ("Recall", metrics["recall"], "Higher recall catches more fraud"),
        ("F1 Score", metrics["f1"], "Balanced fraud detection quality"),
        ("Threshold", model.threshold, "Adjust live decision sensitivity"),
    ]
    for col, (label, value, caption) in zip([k1, k2, k3, k4], cards):
        with col:
            st.markdown(
                f"""
                <div class="card">
                    <div class="metric-title">{label}</div>
                    <div class="metric-value">{value:.3f}</div>
                    <div class="metric-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1.35])
    with left:
        st.markdown("<div class='section-title'>Confusion Matrix</div>", unsafe_allow_html=True)
        fig_cm = make_confusion_figure(cm)
        st.pyplot(fig_cm, use_container_width=True)
    with right:
        st.markdown("<div class='section-title'>Feature Importance</div>", unsafe_allow_html=True)
        fig_imp = make_importance_figure(importance, top_n=12)
        st.pyplot(fig_imp, use_container_width=True)

    st.markdown("---")
    st.markdown("<div class='section-title'>Predict a Transaction</div>", unsafe_allow_html=True)

    example = sample_data.drop(columns=["is_fraud", "fraud_probability_true"]).sample(1, random_state=3).to_dict(orient="records")[0]

    input_col, table_col = st.columns([1.1, 0.9])
    with input_col:
        with st.form(key="predict_form"):
            a1, a2, a3 = st.columns(3)
            with a1:
                amount = st.number_input("Amount", value=float(example["amount"]), min_value=0.0)
                hour = st.slider("Hour", 0, 23, int(example["hour"]))
                channel = st.selectbox("Channel", ["online", "pos", "atm"], index=["online", "pos", "atm"].index(example["channel"]))
            with a2:
                merchant_category = st.selectbox(
                    "Merchant Category",
                    ["groceries", "electronics", "fashion", "travel", "utilities", "health", "gaming", "luxury"],
                    index=1,
                )
                foreign_transaction = st.selectbox("Foreign Transaction", [0, 1], index=int(example["foreign_transaction"]))
                card_present = st.selectbox("Card Present", [0, 1], index=int(example["card_present"]))
            with a3:
                minutes_since_prev = st.number_input("Minutes Since Previous", value=float(example["minutes_since_prev"]), min_value=0.0)
                customer_tenure_days = st.number_input("Customer Tenure Days", value=int(example["customer_tenure_days"]), min_value=1)
                credit_utilization = st.slider("Credit Utilization", 0.0, 1.0, float(example["credit_utilization"]))
                merchant_risk = st.slider("Merchant Risk", 0.0, 1.0, float(example["merchant_risk"]))

            submitted = st.form_submit_button("Analyze Transaction")

        if submitted:
            df_tx = sample_to_input_row(
                example,
                amount=amount,
                hour=hour,
                channel=channel,
                merchant_category=merchant_category,
                foreign_transaction=foreign_transaction,
                card_present=card_present,
                minutes_since_prev=minutes_since_prev,
                customer_tenure_days=customer_tenure_days,
                credit_utilization=credit_utilization,
                merchant_risk=merchant_risk,
            )
            prepared = prepare_inference_features(df_tx, model.artifacts.feature_names)
            probability = float(model.predict_proba(prepared)[0])
            decision = "FRAUD" if probability >= model.threshold else "ALLOW"

            st.markdown(
                f"""
                <div class="card">
                    <div class="metric-title">Fraud Probability</div>
                    <div class="metric-value">{probability:.4f}</div>
                    <div class="metric-caption">Threshold: {model.threshold:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if decision == "FRAUD":
                st.markdown(f"<div class='decision-fraud'>Decision: FRAUD</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='decision-allow'>Decision: ALLOW</div>", unsafe_allow_html=True)

    with table_col:
        st.markdown("<div class='section-title'>Recent Transactions</div>", unsafe_allow_html=True)
        sample = sample_data.drop(columns=["is_fraud", "fraud_probability_true"]).sample(6, random_state=9)
        prepared_sample = prepare_inference_features(sample, model.artifacts.feature_names)
        sample_prob = model.predict_proba(prepared_sample)
        display = sample[["amount", "hour", "channel", "merchant_category", "txns_24h"]].copy()
        display["probability"] = sample_prob
        display["decision"] = display["probability"].apply(lambda p: "FRAUD" if p >= model.threshold else "ALLOW")

        def row_style(row):
            background = "background-color: rgba(239, 68, 68, 0.15);" if row["decision"] == "FRAUD" else "background-color: rgba(34, 197, 94, 0.10);"
            return [background] * len(row)

        st.dataframe(display.style.apply(row_style, axis=1), use_container_width=True, height=340)

    st.markdown("---")
    st.caption("Project artifacts are saved in the `artifacts/` folder.")
