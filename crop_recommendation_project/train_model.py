"""Train, compare, evaluate and save a crop classification model."""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Crop_recommendation.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
RANDOM_STATE = 42

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        print("Dataset not found. Run: python download_dataset.py")
        raise SystemExit(1)

    df = pd.read_csv(DATA_PATH)
    missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    print("\n--- Dataset overview ---")
    print(f"Rows before cleaning: {len(df)}")
    print(f"Missing values:\n{df[FEATURES + [TARGET]].isnull().sum()}")
    duplicate_count = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {duplicate_count}")
    df = df.drop_duplicates().dropna(subset=FEATURES + [TARGET]).copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES)
    if df.empty:
        raise ValueError("No usable rows remain after cleaning.")

    X = df[FEATURES]
    y = df[TARGET].astype(str)
    print(f"Rows after cleaning: {len(df)}")
    print(f"Number of crop classes: {y.nunique()}")
    print(f"Crop labels: {', '.join(sorted(y.unique()))}")

    # Keep a final test set separate from model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1
        ),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5))
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
        ]),
        "Naive Bayes": GaussianNB()
    }

    min_class_count = int(y_train.value_counts().min())
    n_splits = min(5, min_class_count)
    if n_splits < 2:
        raise ValueError("At least two training examples per crop class are required.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    print(f"\n--- Model comparison ({n_splits}-fold stratified CV on training data) ---")
    results = []
    best_name, best_score, best_estimator = None, -1.0, None

    for name, estimator in candidates.items():
        scores = cross_val_score(
            estimator, X_train, y_train, cv=cv,
            scoring="f1_macro", n_jobs=-1
        )
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        print(f"{name}: macro F1 = {mean_score:.4f} (+/- {std_score:.4f})")
        results.append({
            "Model": name,
            "CV Macro F1 Mean": mean_score,
            "CV Macro F1 Std": std_score
        })
        if mean_score > best_score:
            best_name, best_score, best_estimator = name, mean_score, estimator

    best_estimator.fit(X_train, y_train)
    y_pred = best_estimator.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n--- Held-out test-set evaluation ---")
    print(f"Selected model: {best_name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (weighted)")
    print(f"Recall:    {recall:.4f} (weighted)")
    print(f"F1-score:  {f1:.4f} (weighted)")

    for row in results:
        if row["Model"] == best_name:
            row.update({
                "Test Accuracy": accuracy,
                "Test Precision Weighted": precision,
                "Test Recall Weighted": recall,
                "Test F1 Weighted": f1
            })
        else:
            row.update({
                "Test Accuracy": np.nan,
                "Test Precision Weighted": np.nan,
                "Test Recall Weighted": np.nan,
                "Test F1 Weighted": np.nan
            })

    pd.DataFrame(results).sort_values(
        "CV Macro F1 Mean", ascending=False
    ).to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    report = classification_report(y_test, y_pred, zero_division=0)
    (REPORT_DIR / "classification_report.txt").write_text(
        f"Selected model: {best_name}\n"
        f"Test accuracy: {accuracy:.4f}\n\n{report}",
        encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, xticks_rotation=90, cmap="Blues",
        colorbar=False, ax=ax
    )
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Feature importance is available for tree-based models.
    fitted_classifier = best_estimator
    if hasattr(best_estimator, "named_steps"):
        fitted_classifier = best_estimator.named_steps.get("classifier", best_estimator)
    if hasattr(fitted_classifier, "feature_importances_"):
        importances = pd.Series(
            fitted_classifier.feature_importances_, index=FEATURES
        ).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        importances.plot(kind="barh", ax=ax)
        ax.set_title(f"Feature Importance — {best_name}")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "feature_importance.png", dpi=160)
        plt.close(fig)

    joblib.dump(best_estimator, MODEL_DIR / "crop_model.pkl")
    metadata = {
        "selected_model": best_name,
        "features": FEATURES,
        "target": TARGET,
        "test_metrics": {
            "accuracy": float(accuracy),
            "precision_weighted": float(precision),
            "recall_weighted": float(recall),
            "f1_weighted": float(f1)
        },
        "dataset_rows_after_cleaning": int(len(df)),
        "number_of_crop_classes": int(y.nunique()),
        "random_state": RANDOM_STATE
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nSaved:")
    print(f"- {MODEL_DIR / 'crop_model.pkl'}")
    print(f"- {MODEL_DIR / 'model_metadata.json'}")
    print(f"- {REPORT_DIR / 'model_comparison.csv'}")
    print(f"- {REPORT_DIR / 'classification_report.txt'}")
    print(f"- {REPORT_DIR / 'confusion_matrix.png'}")
    print("\nTraining complete. Run: python app.py")

if __name__ == "__main__":
    main()
