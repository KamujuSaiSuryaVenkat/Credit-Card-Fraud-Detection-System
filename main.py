from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from model import FraudDetectionModel
from utils import (
    DatasetConfig,
    create_feature_matrix,
    format_currency,
    generate_synthetic_fraud_data,
    prepare_inference_features,
    train_test_data_split,
)

warnings.filterwarnings("ignore")


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def build_sample_transactions(source: pd.DataFrame) -> pd.DataFrame:
    fraud_like = source[source["is_fraud"] == 1].sample(n=min(2, max(1, (source["is_fraud"] == 1).sum())), random_state=7)
    normal_like = source[source["is_fraud"] == 0].sample(n=3, random_state=11)
    samples = pd.concat([normal_like, fraud_like], ignore_index=True)
    return samples.drop(columns=["is_fraud", "fraud_probability_true"])


def main() -> None:
    print_header("Credit Card Fraud Detection System")

    config = DatasetConfig(n_samples=9000, fraud_rate=0.03, random_state=42)
    data = generate_synthetic_fraud_data(config)
    print(f"Generated dataset: {len(data):,} rows, fraud rate={data['is_fraud'].mean():.2%}")

    features, target = create_feature_matrix(data)
    X_train, X_test, y_train, y_test = train_test_data_split(features, target, test_size=0.25, random_state=42)

    threshold = 0.35
    model = FraudDetectionModel(threshold=threshold, random_state=42)
    model.fit(X_train, y_train)

    results = model.evaluate(X_test, y_test)
    metrics = results["metrics"]
    confusion = results["confusion_matrix"]

    print_header("Evaluation Metrics")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"Threshold: {metrics['threshold']:.2f}")

    print_header("Classification Report")
    print(results["report"])

    print_header("Confusion Matrix")
    print(confusion)

    cm_path = model.plot_confusion_matrix(confusion)
    importance_frame = model.feature_importance()
    fi_path = model.plot_feature_importance(importance_frame, top_n=15)

    print_header("Top Feature Importances")
    print(importance_frame.head(10).to_string(index=False))

    print_header("Saved Artifacts")
    print(f"Model saved to: {Path('artifacts') / 'fraud_detector.joblib'}")
    print(f"Confusion matrix plot: {cm_path}")
    print(f"Feature importance plot: {fi_path}")

    print_header("Sample Predictions")
    sample_transactions = build_sample_transactions(data)
    prepared_samples = prepare_inference_features(sample_transactions, model.artifacts.feature_names)
    predictions = model.predict_proba(prepared_samples)
    decisions = model.predict(prepared_samples)

    for idx, row in sample_transactions.reset_index(drop=True).iterrows():
        probability = float(predictions[idx])
        decision = "FRAUD" if decisions[idx] == 1 else "ALLOW"
        amount_label = format_currency(float(row["amount"]))
        print(
            f"Transaction {idx + 1}: amount={amount_label}, hour={int(row['hour'])}, channel={row['channel']}, "
            f"merchant_category={row['merchant_category']}, probability={probability:.4f}, decision={decision}"
        )

    print_header("Alert Logic Preview")
    demo_transaction = sample_transactions.iloc[[0]].copy()
    demo_prepared = prepare_inference_features(demo_transaction, model.artifacts.feature_names)
    alert = model.predict_transaction(demo_prepared)
    print(f"Probability: {alert['probability']:.4f}")
    print(f"Decision: {alert['decision']}")
    print(f"Rule: probability >= {alert['threshold']:.2f} -> FRAUD else ALLOW")


if __name__ == "__main__":
    main()
