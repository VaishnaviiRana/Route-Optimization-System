import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("       WAYFINDER - REAL DATA MODEL TRAINING")
print("=" * 60)

# 1. Load cleaned dataset
df = pd.read_csv("data/wayfinder_cleaned.csv")

print("\nDataset loaded:", df.shape)

# 2. Select input features and target
features = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "querytime_min",
    "dayofweek",
    "mode"
]

target = "traffic_s"

X = df[features].copy()
y = df[target] / 60  # Convert seconds into minutes

# 3. Remove invalid target values
valid = y.notna() & (y > 0) & np.isfinite(y)

X = X.loc[valid]
y = y.loc[valid]
groups = df.loc[valid, "tripid"]

# 4. Separate numerical and categorical features
numeric_features = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "querytime_min",
    "dayofweek"
]

categorical_features = ["mode"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 5. Split data by trip ID to reduce route leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Limit training size to keep execution manageable
if len(X_train) > 150000:
    X_train = X_train.sample(
        n=150000,
        random_state=42
    )
    y_train = y_train.loc[X_train.index]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=60,
        max_depth=18,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
}

results = {}
best_rmse = float("inf")
best_model = None
best_name = ""

# 7. Train and evaluate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    print("MAE:", round(mae, 3), "minutes")
    print("RMSE:", round(rmse, 3), "minutes")
    print("R2 Score:", round(r2, 4))

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = pipeline
        best_name = name

# 8. Save best model
joblib.dump(best_model, "best_model.pkl")

print("\n" + "=" * 60)
print("BEST MODEL:", best_name)
print("BEST RMSE:", round(best_rmse, 3), "minutes")
print("MODEL SAVED AS best_model.pkl")
print("=" * 60)

# 9. Save comparison results
pd.DataFrame(results).T.to_csv(
    "model_comparison.csv"
)

print("\nModel comparison saved successfully!")