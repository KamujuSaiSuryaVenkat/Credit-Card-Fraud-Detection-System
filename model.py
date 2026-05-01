from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from utils import prepare_inference_features


@dataclass(frozen=True)
class FraudModelArtifacts:
    pipeline: Pipeline
    feature_names: List[str]
    numeric_features: List[str]
    categorical_features: List[str]


class FraudDetectionModel:
    def __init__(self, threshold: float = 0.35, random_state: int = 42):
        self.threshold = threshold
        self.random_state = random_state
        self.artifacts: FraudModelArtifacts | None = None
        self.metrics: Dict[str, float] = {}
        self.model_path = Path("artifacts") / "fraud_detector.joblib"
        self.cm_path = Path("artifacts") / "confusion_matrix.png"
        self.fi_path = Path("artifacts") / "feature_importance.png"

    @staticmethod
    def _split_feature_types(features: pd.DataFrame) -> Tuple[List[str], List[str]]:
        categorical = [
            "merchant_category",
            "channel",
            "region",
            "device_type",
        ]
        numeric = [column for column in features.columns if column not in categorical]
        return numeric, categorical

    def _build_pipeline(self, features: pd.DataFrame) -> Pipeline:
        numeric_features, categorical_features = self._split_feature_types(features)

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features),
            ],
            remainder="drop",
        )

        classifier = RandomForestClassifier(
            n_estimators=350,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=self.random_state,
            n_jobs=-1,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        return pipeline

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        pipeline = self._build_pipeline(X_train)
        pipeline.fit(X_train, y_train)
        numeric_features, categorical_features = self._split_feature_types(X_train)
        self.artifacts = FraudModelArtifacts(
            pipeline=pipeline,
            feature_names=list(X_train.columns),
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        self._save_model()

    def _save_model(self) -> None:
        if self.artifacts is None:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.artifacts.pipeline,
                "threshold": self.threshold,
                "feature_names": self.artifacts.feature_names,
                "numeric_features": self.artifacts.numeric_features,
                "categorical_features": self.artifacts.categorical_features,
            },
            self.model_path,
        )

    @classmethod
    def load(cls, path: str | Path = Path("artifacts") / "fraud_detector.joblib") -> "FraudDetectionModel":
        payload = joblib.load(path)
        instance = cls(threshold=payload.get("threshold", 0.35))
        instance.artifacts = FraudModelArtifacts(
            pipeline=payload["pipeline"],
            feature_names=payload["feature_names"],
            numeric_features=payload["numeric_features"],
            categorical_features=payload["categorical_features"],
        )
        return instance

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.artifacts is None:
            raise RuntimeError("Model is not trained yet.")
        prepared = prepare_inference_features(X, self.artifacts.feature_names)
        return self.artifacts.pipeline.predict_proba(prepared)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return (probabilities >= self.threshold).astype(int)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
        probabilities = self.predict_proba(X_test)
        predictions = (probabilities >= self.threshold).astype(int)

        metrics = {
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "threshold": self.threshold,
        }
        self.metrics = metrics
        report = classification_report(y_test, predictions, digits=4, zero_division=0)
        cm = confusion_matrix(y_test, predictions)
        return {"metrics": metrics, "report": report, "confusion_matrix": cm, "probabilities": probabilities}

    def feature_importance(self) -> pd.DataFrame:
        if self.artifacts is None:
            raise RuntimeError("Model is not trained yet.")
        classifier = self.artifacts.pipeline.named_steps["classifier"]
        preprocessor = self.artifacts.pipeline.named_steps["preprocessor"]

        feature_names: List[str] = []
        for name, transformer, columns in preprocessor.transformers_:
            if name == "num":
                feature_names.extend(list(columns))
            elif name == "cat":
                onehot = transformer.named_steps["onehot"]
                expanded = list(onehot.get_feature_names_out(columns))
                feature_names.extend(expanded)

        importances = classifier.feature_importances_
        importance_frame = pd.DataFrame({"feature": feature_names, "importance": importances})
        importance_frame = importance_frame.sort_values("importance", ascending=False).reset_index(drop=True)
        return importance_frame

    def plot_confusion_matrix(self, confusion: np.ndarray) -> Path:
        self.cm_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        image = ax.imshow(confusion, cmap="Blues")
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["ALLOW", "FRAUD"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["ALLOW", "FRAUD"])

        for row in range(confusion.shape[0]):
            for col in range(confusion.shape[1]):
                ax.text(col, row, int(confusion[row, col]), ha="center", va="center", color="black", fontsize=12)

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(self.cm_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return self.cm_path

    def plot_feature_importance(self, importance_frame: pd.DataFrame, top_n: int = 15) -> Path:
        self.fi_path.parent.mkdir(parents=True, exist_ok=True)
        top_features = importance_frame.head(top_n).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9.5, 6.8))
        ax.barh(top_features["feature"], top_features["importance"], color="#d97706")
        ax.set_title(f"Top {min(top_n, len(top_features))} Feature Importances")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        fig.savefig(self.fi_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return self.fi_path

    def predict_transaction(self, transaction: pd.DataFrame) -> Dict[str, object]:
        probability = float(self.predict_proba(transaction)[0])
        decision = "FRAUD" if probability >= self.threshold else "ALLOW"
        return {
            "probability": probability,
            "decision": decision,
            "threshold": self.threshold,
        }
