from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetConfig:
    n_samples: int = 8000
    fraud_rate: float = 0.03
    random_state: int = 42


CATEGORIES = ["groceries", "electronics", "fashion", "travel", "utilities", "health", "gaming", "luxury"]
CHANNELS = ["online", "pos", "atm"]
REGIONS = ["north", "south", "east", "west"]
DEVICE_TYPES = ["mobile", "desktop", "tablet"]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def generate_synthetic_fraud_data(config: DatasetConfig = DatasetConfig()) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_state)
    n = config.n_samples

    customer_id = rng.integers(10000, 12000, size=n)
    merchant_id = rng.integers(2000, 2600, size=n)
    merchant_category = rng.choice(CATEGORIES, size=n, p=[0.20, 0.15, 0.14, 0.10, 0.15, 0.12, 0.08, 0.06])
    channel = rng.choice(CHANNELS, size=n, p=[0.58, 0.30, 0.12])
    region = rng.choice(REGIONS, size=n)
    device_type = rng.choice(DEVICE_TYPES, size=n, p=[0.62, 0.28, 0.10])

    hour = rng.integers(0, 24, size=n)
    day_of_week = rng.integers(0, 7, size=n)
    amount = rng.lognormal(mean=3.0, sigma=0.9, size=n)
    amount = np.clip(amount, 1.0, 5000.0)

    customer_tenure_days = rng.integers(15, 3650, size=n)
    avg_amount_30d = np.clip(amount * rng.uniform(0.4, 1.6, size=n), 1.0, None)
    std_amount_30d = np.clip(avg_amount_30d * rng.uniform(0.1, 0.75, size=n), 0.5, None)
    txns_24h = rng.poisson(lam=2.2, size=n)
    txns_7d = np.clip(txns_24h + rng.poisson(lam=6.0, size=n), 1, None)
    txns_30d = np.clip(txns_7d + rng.poisson(lam=22.0, size=n), 1, None)
    minutes_since_prev = np.clip(rng.exponential(scale=180.0, size=n), 0.0, 1440.0)
    distance_from_home_km = np.clip(rng.gamma(shape=2.0, scale=18.0, size=n), 0.0, 500.0)
    foreign_transaction = rng.binomial(1, 0.14, size=n)
    card_present = rng.binomial(1, 0.71, size=n)
    is_recurring = rng.binomial(1, 0.29, size=n)
    credit_utilization = np.clip(rng.beta(2.1, 3.8, size=n), 0.0, 1.0)
    prior_chargebacks = rng.poisson(lam=0.12, size=n)
    merchant_risk = np.clip(rng.beta(1.6, 4.8, size=n), 0.0, 1.0)

    night_txn = ((hour >= 0) & (hour <= 5)).astype(int)
    weekend = (day_of_week >= 5).astype(int)

    amount_ratio = amount / (avg_amount_30d + 1.0)
    velocity_score = _sigmoid((txns_24h - 2.0) * 0.9 + (txns_7d - 8.0) * 0.08)
    cash_pressure = np.clip(credit_utilization * 0.7 + amount_ratio * 0.25 + merchant_risk * 0.15, 0.0, 2.0)

    fraud_logit = (
        -3.6
        + 1.15 * np.log1p(amount / 120.0)
        + 1.30 * night_txn
        + 1.10 * foreign_transaction
        + 0.85 * (txns_24h >= 4).astype(int)
        + 0.55 * (minutes_since_prev < 8).astype(int)
        + 0.75 * merchant_risk
        + 0.45 * cash_pressure
        + 0.55 * (channel == "online").astype(int)
        + 0.35 * (device_type == "mobile").astype(int)
        + 0.22 * weekend
        + 0.28 * prior_chargebacks
        - 0.25 * card_present
        + 0.12 * is_recurring
    )

    fraud_probability = _sigmoid(fraud_logit)
    labels = rng.binomial(1, np.clip(fraud_probability, 0.001, 0.98))

    frame = pd.DataFrame(
        {
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "merchant_category": merchant_category,
            "channel": channel,
            "region": region,
            "device_type": device_type,
            "hour": hour,
            "day_of_week": day_of_week,
            "amount": np.round(amount, 2),
            "customer_tenure_days": customer_tenure_days,
            "avg_amount_30d": np.round(avg_amount_30d, 2),
            "std_amount_30d": np.round(std_amount_30d, 2),
            "txns_24h": txns_24h,
            "txns_7d": txns_7d,
            "txns_30d": txns_30d,
            "minutes_since_prev": np.round(minutes_since_prev, 2),
            "distance_from_home_km": np.round(distance_from_home_km, 2),
            "foreign_transaction": foreign_transaction,
            "card_present": card_present,
            "is_recurring": is_recurring,
            "credit_utilization": np.round(credit_utilization, 4),
            "prior_chargebacks": prior_chargebacks,
            "merchant_risk": np.round(merchant_risk, 4),
            "night_txn": night_txn,
            "weekend": weekend,
            "velocity_score": np.round(velocity_score, 4),
            "fraud_probability_true": np.round(fraud_probability, 4),
            "is_fraud": labels,
        }
    )
    return frame


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["log_amount"] = np.log1p(enriched["amount"])
    enriched["amount_to_avg_ratio"] = enriched["amount"] / (enriched["avg_amount_30d"] + 1.0)
    enriched["amount_to_std_ratio"] = enriched["amount"] / (enriched["std_amount_30d"] + 1.0)
    enriched["velocity_24h_per_hour"] = enriched["txns_24h"] / (enriched["minutes_since_prev"] + 1.0)
    enriched["rapid_repeat_flag"] = (enriched["minutes_since_prev"] < 10).astype(int)
    enriched["night_risk"] = ((enriched["hour"] >= 0) & (enriched["hour"] <= 5)).astype(int)
    enriched["high_amount_flag"] = (enriched["amount"] > enriched["amount"].quantile(0.85)).astype(int)
    enriched["risk_interaction"] = (
        enriched["night_risk"] * enriched["foreign_transaction"] + enriched["high_amount_flag"] * enriched["merchant_risk"]
    )
    return enriched


def create_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    engineered = add_engineered_features(df)
    target = engineered["is_fraud"].astype(int)
    features = engineered.drop(columns=["is_fraud", "fraud_probability_true"])
    return features, target


def prepare_inference_features(df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    engineered = add_engineered_features(df)
    prepared = engineered.copy()
    for column in ["is_fraud", "fraud_probability_true"]:
        if column in prepared.columns:
            prepared = prepared.drop(columns=column)

    missing_columns = [column for column in feature_names if column not in prepared.columns]
    for column in missing_columns:
        prepared[column] = 0

    return prepared[feature_names]


def train_test_data_split(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.25,
    random_state: int = 42,
):
    return train_test_split(features, target, test_size=test_size, random_state=random_state, stratify=target)


def format_currency(value: float) -> str:
    return f"${value:,.2f}"
