import os
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.features import ENGINEERED_FEATURES, engineer_features, label_congestion
from src.recommender import compute_recommendation_scores

app = Flask(__name__)
CORS(app)

# -----------------------------------
# 1. LOAD MODELS AND DATASET
# -----------------------------------

MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")
CLASSIFIER_PATH = os.path.join(BASE_DIR, "congestion_classifier.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "wayfinder_cleaned.csv")

model = joblib.load(MODEL_PATH)
classifier = joblib.load(CLASSIFIER_PATH) if os.path.exists(CLASSIFIER_PATH) else None

df = pd.read_csv(DATA_PATH)

required_columns = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "traffic_s",
    "querytime_min",
    "dayofweek",
    "mode",
]

df = df[required_columns].copy()
for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df.dropna(inplace=True)
df = df[
    (df["dist_m"] > 0)
    & (df["time_s"] > 0)
    & (df["notraffic_s"] > 0)
    & (df["traffic_s"] > 0)
    & (df["mode"] == 0)
]

MIN_DISTANCE = float(df["dist_m"].min())
MAX_DISTANCE = float(df["dist_m"].max())

print("Dataset loaded successfully! Records:", len(df))
print("Congestion classifier loaded:", classifier is not None)


# -----------------------------------
# 2. HISTORICAL TRAFFIC RATIO
# -----------------------------------


def get_historical_ratio(querytime_min: float, dayofweek: int):
    same_day = df[df["dayofweek"] == dayofweek]
    if len(same_day) == 0:
        same_day = df

    same_time = same_day[abs(same_day["querytime_min"] - querytime_min) <= 60]
    sample = (same_time if len(same_time) > 0 else same_day).copy()
    sample["time_difference"] = abs(sample["querytime_min"] - querytime_min)
    sample = sample.nsmallest(100, "time_difference")

    if len(sample) == 0:
        return 1.0, 0

    ratios = sample["notraffic_s"] / sample["time_s"]
    return float(ratios.median()), len(sample)


def predict_congestion(features_df: pd.DataFrame, fallback_ratio: float):
    """Predict Low/Medium/High congestion and confidence without leaking target."""
    if classifier is not None:
        label = str(classifier.predict(features_df)[0])
        confidence = None
        if hasattr(classifier, "predict_proba"):
            probs = classifier.predict_proba(features_df)[0]
            confidence = round(float(np.max(probs)) * 100.0, 1)
        return label, confidence

    label = str(label_congestion(pd.Series([fallback_ratio])).iloc[0])
    return label, None


# -----------------------------------
# 3. HEALTH CHECK API
# -----------------------------------


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "WAYFINDER ML API is running",
        "total_records": len(df),
        "max_training_distance_km": round(MAX_DISTANCE / 1000, 2),
        "classifier_loaded": classifier is not None,
    })


# -----------------------------------
# 4. MULTIPLE ROUTE PREDICTION API
# -----------------------------------


@app.route("/predict-multiple", methods=["POST"])
def predict_multiple():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data received"}), 400

        routes = data.get("routes", [])
        querytime_min = float(data.get("querytime_min", 720))
        dayofweek = int(data.get("dayofweek", 0))
        preference = str(data.get("preference", "balanced")).lower()

        if not routes:
            return jsonify({"error": "No routes received"}), 400

        ratio, records_used = get_historical_ratio(querytime_min, dayofweek)
        results = []

        for index, route in enumerate(routes):
            distance_m = float(route.get("distance_m", 0))
            duration_s = float(route.get("duration_s", 0))
            if distance_m <= 0 or duration_s <= 0:
                continue

            no_traffic_s = duration_s * ratio

            raw_features = pd.DataFrame([{
                "dist_m": distance_m,
                "time_s": duration_s,
                "notraffic_s": no_traffic_s,
                "querytime_min": querytime_min,
                "dayofweek": dayofweek,
                "mode": 0,
            }])
            engineered_df = engineer_features(raw_features)[ENGINEERED_FEATURES]

            if distance_m <= MAX_DISTANCE:
                predicted_time = float(model.predict(engineered_df)[0])
                prediction_source = "Machine Learning"
            else:
                predicted_time = duration_s / 60.0
                prediction_source = "OSRM Estimate"

            if not np.isfinite(predicted_time) or predicted_time <= 0:
                continue

            delay_ratio = (predicted_time * 60.0) / max(no_traffic_s, 1.0)
            congestion_level, congestion_confidence = predict_congestion(
                engineered_df, delay_ratio
            )

            results.append({
                "route_number": index + 1,
                "distance_km": round(distance_m / 1000, 2),
                "osrm_duration_min": round(duration_s / 60, 2),
                "predicted_travel_time": round(predicted_time, 2),
                "unit": "minutes",
                "prediction_source": prediction_source,
                "historical_records_used": records_used,
                "outside_training_distance_range": distance_m > MAX_DISTANCE,
                "congestion_level": congestion_level,
                "congestion_confidence": congestion_confidence,
            })

        if not results:
            return jsonify({"error": "Could not generate route predictions"}), 400

        scored_results = compute_recommendation_scores(results, preference=preference)
        recommended_route = scored_results[0]

        return jsonify({
            "status": "success",
            "preference": preference,
            "routes": scored_results,
            "recommended_route": recommended_route,
            "message": "Route predictions generated successfully",
        })

    except Exception as e:
        print("Prediction Error:", str(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
