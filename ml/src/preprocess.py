import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("../data/traffic_data.csv") 

print("========== ORIGINAL DATASET ==========")
print(data.head())

print("\nDataset Shape:", data.shape)


# ==========================================
# 2. DATA INSPECTION
# ==========================================

print("\n========== DATA TYPES ==========")
print(data.dtypes)

print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(data.duplicated().sum())


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

# Numerical column
data["distance_km"] = data["distance_km"].fillna(
    data["distance_km"].median()
)

# Categorical columns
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


# ==========================================
# 4. REMOVE DUPLICATES
# ==========================================

data = data.drop_duplicates()


# ==========================================
# 5. ENCODE CATEGORICAL FEATURES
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
# 6. FEATURE ENGINEERING
# ==========================================

# Effect of traffic on distance
data["traffic_distance"] = (
    data["distance_km"] * data["traffic_level"]
)

# Effect of rain on distance
data["rain_distance"] = (
    data["distance_km"] * data["weather"]
)


# ==========================================
# 7. DISPLAY PROCESSED DATA
# ==========================================

print("\n========== PROCESSED DATA ==========")
print(data.head())


# ==========================================
# 8. FEATURES AND TARGET
# ==========================================

X = data.drop("travel_time_min", axis=1)

y = data["travel_time_min"]


# ==========================================
# 9. FEATURE SELECTION
# ==========================================

selected_features = [
    "distance_km",
    "traffic_level",
    "weather",
    "time_of_day",
    "day_type",
    "traffic_distance",
    "rain_distance"
]

X = X[selected_features]

print("\n========== SELECTED FEATURES ==========")
print(X.columns.tolist())


# ==========================================
# 10. TRAIN-TEST SPLIT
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
# 11. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n========== FEATURE SCALING ==========")
print("Feature scaling completed successfully.")


# ==========================================
# FINAL
# ==========================================

print("\n======================================")
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("======================================")