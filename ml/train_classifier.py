import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    engineer_features,
    label_congestion,
)


def build_preprocessor() -> ColumnTransformer:
    """Create dense preprocessor compatible with all classifiers including GaussianNB."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def main():
    print("=" * 60)
    print("      WAYFINDER - CONGESTION CLASSIFICATION COMPARISON")
    print("=" * 60)

    data_path = os.path.join(BASE_DIR, "data", "wayfinder_cleaned.csv")
    df = pd.read_csv(data_path)

    required = ["dist_m", "time_s", "notraffic_s", "traffic_s", "querytime_min", "dayofweek", "mode", "tripid"]
    df = df.dropna(subset=required).copy()
    df = df[
        (df["dist_m"] > 0)
        & (df["time_s"] > 0)
        & (df["notraffic_s"] > 0)
        & (df["traffic_s"] > 0)
    ].copy()

    df = engineer_features(df)
    df["congestion_level"] = label_congestion(df["traffic_s"] / df["notraffic_s"])

    print("\nCongestion class distribution:")
    print(df["congestion_level"].value_counts())

    X = df[ENGINEERED_FEATURES].copy()
    y = df["congestion_level"]
    groups = df["tripid"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train_full, X_test_full = X.iloc[train_idx], X.iloc[test_idx]
    y_train_full, y_test_full = y.iloc[train_idx], y.iloc[test_idx]
    groups_train_full = groups.iloc[train_idx]

    # Sample to keep KNN and RBF SVM training fast
    train_sample_idx = X_train_full.sample(n=min(15000, len(X_train_full)), random_state=42).index
    test_sample_idx = X_test_full.sample(n=min(10000, len(X_test_full)), random_state=42).index

    X_train = X_train_full.loc[train_sample_idx]
    y_train = y_train_full.loc[train_sample_idx]
    groups_train = groups_train_full.loc[train_sample_idx]

    X_test = X_test_full.loc[test_sample_idx]
    y_test = y_test_full.loc[test_sample_idx]

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=11),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    }

    rows = []
    best_f1 = -1.0
    best_model = None
    best_name = ""
    best_preds = None

    for name, clf in classifiers.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

        rows.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
        })
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_name = name
            best_preds = preds

    results_df = pd.DataFrame(rows).sort_values(by="F1_Score", ascending=False)
    results_df.to_csv(os.path.join(BASE_DIR, "classification_comparison.csv"), index=False)

    print("\n" + "=" * 60)
    print(f"BEST CLASSIFIER: {best_name} (F1={best_f1:.4f})")
    print("=" * 60)
    print(classification_report(y_test, best_preds, zero_division=0))

    # 5-fold GroupKFold CV on the winning classifier
    gkf = GroupKFold(n_splits=5)
    cv_f1 = cross_val_score(
        best_model,
        X_train,
        y_train,
        groups=groups_train,
        cv=gkf,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    print(f"5-Fold GroupKFold F1 Mean: {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f})")

    # Save confusion matrix figure
    labels = ["Low", "Medium", "High"]
    cm = confusion_matrix(y_test, best_preds, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    model_path = os.path.join(BASE_DIR, "congestion_classifier.pkl")
    joblib.dump(best_model, model_path)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Saved congestion_classifier.pkl ({size_mb:.2f} MB) and confusion_matrix.png!")


if __name__ == "__main__":
    main()
