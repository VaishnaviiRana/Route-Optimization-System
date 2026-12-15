import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("../data/traffic_data.csv")

print("========== DATASET LOADED ==========")
print(data.head())
print("\nDataset Shape:", data.shape)


# ==========================================
# 2. DATA CLEANING
# ==========================================

print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

print("\nDuplicate rows:", data.duplicated().sum())

# Fill missing numerical values
data["distance_km"] = data["distance_km"].fillna(
    data["distance_km"].median()
)

# Fill missing categorical values
categorical_columns = [
    "traffic_level",
    "weather",
    "time_of_day",
    "day_type"
]

for column in categorical_columns:
    data[column] = data[column].fillna(
        data[column].mode()[0]
    )

# Remove duplicate rows
data = data.drop_duplicates()


# ==========================================
# 3. ENCODE CATEGORICAL DATA
# ==========================================

data["traffic_level"] = data["traffic_level"].map({
    "Low": 0,
    "Medium": 1,
    "High": 2
})

data["weather"] = data["weather"].map({
    "Clear": 0,
    "Rain": 1
})

data["time_of_day"] = data["time_of_day"].map({
    "Morning": 0,
    "Afternoon": 1,
    "Evening": 2
})

data["day_type"] = data["day_type"].map({
    "Weekday": 0,
    "Weekend": 1
})


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

data["traffic_distance"] = (
    data["distance_km"] *
    data["traffic_level"]
)

data["rain_distance"] = (
    data["distance_km"] *
    data["weather"]
)


# ==========================================
# 5. FEATURES AND TARGET
# ==========================================

features = [
    "distance_km",
    "traffic_level",
    "weather",
    "time_of_day",
    "day_type",
    "traffic_distance",
    "rain_distance"
]

X = data[features]
y = data["travel_time_min"]


# ==========================================
# 6. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 7. SIMPLE LINEAR REGRESSION
# ==========================================

simple_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

simple_model.fit(
    X_train[["distance_km"]],
    y_train
)

simple_predictions = simple_model.predict(
    X_test[["distance_km"]]
)


# ==========================================
# 8. MULTIPLE LINEAR REGRESSION
# ==========================================

multiple_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

multiple_model.fit(
    X_train,
    y_train
)

multiple_predictions = multiple_model.predict(
    X_test
)


# ==========================================
# 9. POLYNOMIAL REGRESSION
# ==========================================

polynomial_model = Pipeline([
    ("scaler", StandardScaler()),
    ("polynomial", PolynomialFeatures(
        degree=2,
        include_bias=False
    )),
    ("model", LinearRegression())
])

polynomial_model.fit(
    X_train,
    y_train
)

polynomial_predictions = polynomial_model.predict(
    X_test
)


# ==========================================
# 10. RANDOM FOREST REGRESSION
# ==========================================

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

random_forest_model.fit(
    X_train,
    y_train
)

random_forest_predictions = random_forest_model.predict(
    X_test
)


# ==========================================
# 11. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        actual,
        predicted
    )

    print("\n------------------------------------------")
    print(name)
    print("------------------------------------------")

    print("MAE :", round(mae, 2))
    print("MSE :", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R²  :", round(r2, 2))

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# ==========================================
# 12. COMPARE ALL MODELS
# ==========================================

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

results = []

results.append(
    evaluate_model(
        "Simple Linear Regression",
        y_test,
        simple_predictions
    )
)

results.append(
    evaluate_model(
        "Multiple Linear Regression",
        y_test,
        multiple_predictions
    )
)

results.append(
    evaluate_model(
        "Polynomial Regression",
        y_test,
        polynomial_predictions
    )
)

results.append(
    evaluate_model(
        "Random Forest Regression",
        y_test,
        random_forest_predictions
    )
)


# ==========================================
# 13. RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n==========================================")
print("FINAL MODEL COMPARISON")
print("==========================================")

print(
    results_df[
        ["Model", "MAE", "MSE", "RMSE", "R2"]
    ].round(2)
)


# ==========================================
# 14. SELECT BEST MODEL
# ==========================================

best_index = results_df["RMSE"].idxmin()

best_model_name = results_df.loc[
    best_index,
    "Model"
]

print("\n==========================================")
print("BEST MODEL")
print("==========================================")

print("Best Model:", best_model_name)

print(
    "Lowest RMSE:",
    round(
        results_df.loc[best_index, "RMSE"],
        2
    )
)


# ==========================================
# 15. SELECT MODEL OBJECT
# ==========================================

if best_model_name == "Simple Linear Regression":

    best_model = simple_model

elif best_model_name == "Multiple Linear Regression":

    best_model = multiple_model

elif best_model_name == "Polynomial Regression":

    best_model = polynomial_model

else:

    best_model = random_forest_model


# ==========================================
# 16. ACTUAL VS PREDICTED GRAPH
# ==========================================

best_predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions
)

plt.xlabel("Actual Travel Time (minutes)")
plt.ylabel("Predicted Travel Time (minutes)")
plt.title("Actual vs Predicted Travel Time")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "../actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 17. MODEL COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(
    results_df["Model"],
    results_df["RMSE"]
)

plt.xlabel("Model")
plt.ylabel("RMSE")
plt.title("Model Comparison using RMSE")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    "../model_rmse_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 18. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================

importance = random_forest_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n==========================================")
print("FEATURE IMPORTANCE")
print("==========================================")

print(
    feature_importance.round(3)
)


# ==========================================
# 19. FEATURE IMPORTANCE GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "../feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 20. EDA GRAPH 1
# DISTANCE VS TRAVEL TIME
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    data["distance_km"],
    data["travel_time_min"]
)

plt.xlabel("Distance (km)")
plt.ylabel("Travel Time (min)")
plt.title("Distance vs Travel Time")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "../distance_vs_travel_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 21. EDA GRAPH 2
# TRAFFIC VS TRAVEL TIME
# ==========================================

traffic_data = [
    data[data["traffic_level"] == 0]["travel_time_min"],
    data[data["traffic_level"] == 1]["travel_time_min"],
    data[data["traffic_level"] == 2]["travel_time_min"]
]

plt.figure(figsize=(8, 5))

plt.boxplot(
    traffic_data,
    tick_labels=["Low", "Medium", "High"]
)

plt.xlabel("Traffic Level")
plt.ylabel("Travel Time (min)")
plt.title("Traffic Level vs Travel Time")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "../traffic_vs_travel_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 22. EDA GRAPH 3
# WEATHER VS TRAVEL TIME
# ==========================================

weather_data = [
    data[data["weather"] == 0]["travel_time_min"],
    data[data["weather"] == 1]["travel_time_min"]
]

plt.figure(figsize=(8, 5))

plt.boxplot(
    weather_data,
    tick_labels=["Clear", "Rain"]
)

plt.xlabel("Weather")
plt.ylabel("Travel Time (min)")
plt.title("Weather vs Travel Time")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "../weather_vs_travel_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 23. EDA GRAPH 4
# TIME OF DAY VS TRAVEL TIME
# ==========================================

time_data = [
    data[data["time_of_day"] == 0]["travel_time_min"],
    data[data["time_of_day"] == 1]["travel_time_min"],
    data[data["time_of_day"] == 2]["travel_time_min"]
]

plt.figure(figsize=(8, 5))

plt.boxplot(
    time_data,
    tick_labels=["Morning", "Afternoon", "Evening"]
)

plt.xlabel("Time of Day")
plt.ylabel("Travel Time (min)")
plt.title("Time of Day vs Travel Time")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "../time_of_day_vs_travel_time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 24. SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    "../model.pkl"
)

print("\n==========================================")
print("MODEL SAVED SUCCESSFULLY")
print("==========================================")

print("Model:", best_model_name)
print("Location: ml/model.pkl")


# ==========================================
# 25. GRAPH GENERATION COMPLETE
# ==========================================

print("\n==========================================")
print("ALL GRAPHS SAVED SUCCESSFULLY")
print("==========================================")

print("1. distance_vs_travel_time.png")
print("2. traffic_vs_travel_time.png")
print("3. weather_vs_travel_time.png")
print("4. time_of_day_vs_travel_time.png")
print("5. actual_vs_predicted.png")
print("6. model_rmse_comparison.png")
print("7. feature_importance.png")

print("\nTraining and graph generation completed!")