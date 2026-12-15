import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    engineer_features,
)


def build_preprocessor() -> ColumnTransformer:
    """Create column transformer for numeric scaling and mode encoding."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def evaluate_predictions(y_true, y_pred) -> dict:
    """Compute MAE, MSE, RMSE, and R2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def main():
    print("=" * 60)
    print("   WAYFINDER - FEATURE ENGINEERING, REGRESSION & VALIDATION")
    print("=" * 60)

    data_path = os.path.join(BASE_DIR, "data", "wayfinder_cleaned.csv")
    df = pd.read_csv(data_path)
    print(f"\nDataset loaded: {df.shape}")

    required = ["dist_m", "time_s", "notraffic_s", "traffic_s", "querytime_min", "dayofweek", "mode", "tripid"]
    df = df.dropna(subset=required).copy()
    df = df[
        (df["dist_m"] > 0)
        & (df["time_s"] > 0)
        & (df["notraffic_s"] > 0)
        & (df["traffic_s"] > 0)
    ].copy()

    df = engineer_features(df)
    X = df[ENGINEERED_FEATURES].copy()
    y = df["traffic_s"] / 60.0
    groups = df["tripid"]

    # GroupShuffleSplit to prevent trip leakage between train and test
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train_full, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train_full, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train_full = groups.iloc[train_idx]

    if len(X_train_full) > 120000:
        sample_idx = X_train_full.sample(n=120000, random_state=42).index
        X_train = X_train_full.loc[sample_idx]
        y_train = y_train_full.loc[sample_idx]
        groups_train = groups_train_full.loc[sample_idx]
    else:
        X_train, y_train, groups_train = X_train_full, y_train_full, groups_train_full

    print(f"Training records: {len(X_train)} | Testing records: {len(X_test)}")

    # Feature selection (SelectKBest F-test on numeric features)
    selector = SelectKBest(score_func=f_regression, k="all")
    X_num_scaled = StandardScaler().fit_transform(X_train[NUMERIC_FEATURES])
    selector.fit(X_num_scaled, y_train)
    fs_df = pd.DataFrame({
        "Feature": NUMERIC_FEATURES,
        "F_Score": selector.scores_,
        "P_Value": selector.pvalues_,
    }).sort_values(by="F_Score", ascending=False)
    fs_df.to_csv(os.path.join(BASE_DIR, "feature_selection.csv"), index=False)
    print("\nTop Features (SelectKBest F-test):")
    print(fs_df.head(6).to_string(index=False))

    # Define regression models
    models = {
        "Linear Regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LinearRegression()),
        ]),
        "Polynomial Regression (deg=2)": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=50,
                max_depth=16,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }

    results = {}
    best_rmse = float("inf")
    best_model = None
    best_name = ""

    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        results[name] = metrics
        print(
            f"MAE: {metrics['MAE']:.3f} min | MSE: {metrics['MSE']:.3f} | "
            f"RMSE: {metrics['RMSE']:.3f} min | R2: {metrics['R2']:.4f}"
        )
        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_model = pipeline
            best_name = name

    pd.DataFrame(results).T.to_csv(os.path.join(BASE_DIR, "model_comparison.csv"))
    joblib.dump(best_model, os.path.join(BASE_DIR, "best_model.pkl"))
    print(f"\nBest Regression Model: {best_name} (RMSE={best_rmse:.3f} min)")

    # 5-Fold GroupKFold Cross-Validation on a 50k subset for runtime efficiency
    cv_sample = X_train.sample(n=min(50000, len(X_train)), random_state=42)
    y_cv = y_train.loc[cv_sample.index]
    g_cv = groups_train.loc[cv_sample.index]
    gkf = GroupKFold(n_splits=5)

    cv_rows = []
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            cv_sample,
            y_cv,
            groups=g_cv,
            cv=gkf,
            scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"),
            n_jobs=-1,
        )
        cv_rows.append({
            "Model": name,
            "CV_RMSE_Mean": float(-scores["test_neg_root_mean_squared_error"].mean()),
            "CV_RMSE_Std": float(scores["test_neg_root_mean_squared_error"].std()),
            "CV_MAE_Mean": float(-scores["test_neg_mean_absolute_error"].mean()),
            "CV_R2_Mean": float(scores["test_r2"].mean()),
        })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(BASE_DIR, "cv_results.csv"), index=False)
    print("\n5-Fold GroupKFold Cross-Validation:")
    print(cv_df.round(4).to_string(index=False))

    # Bias-Variance / Overfitting vs Underfitting Curve across Random Forest max_depth
    depths = [3, 6, 10, 14, 18, 24]
    train_rmses, val_rmses = [], []
    bv_train = cv_sample.iloc[:35000]
    bv_val = cv_sample.iloc[35000:]
    y_bv_train = y_cv.loc[bv_train.index]
    y_bv_val = y_cv.loc[bv_val.index]

    for depth in depths:
        rf_pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=30,
                max_depth=depth,
                random_state=42,
                n_jobs=-1,
            )),
        ])
        rf_pipe.fit(bv_train, y_bv_train)
        train_rmse = float(np.sqrt(mean_squared_error(y_bv_train, rf_pipe.predict(bv_train))))
        val_rmse = float(np.sqrt(mean_squared_error(y_bv_val, rf_pipe.predict(bv_val))))
        train_rmses.append(train_rmse)
        val_rmses.append(val_rmse)

    plt.figure(figsize=(8, 5))
    plt.plot(depths, train_rmses, marker="o", label="Training RMSE (Bias Check)")
    plt.plot(depths, val_rmses, marker="s", label="Validation RMSE (Variance Check)")
    plt.xlabel("Random Forest Max Depth (Model Complexity)")
    plt.ylabel("RMSE (minutes)")
    plt.title("Bias-Variance Trade-off: Underfitting vs Overfitting")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "bias_variance_curve.png"), dpi=200)
    plt.close()
    print("\nSaved bias_variance_curve.png, feature_selection.csv, and cv_results.csv!")


if __name__ == "__main__":
    main()
