from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)


# -----------------------------------
# 1. LOAD MODEL AND DATASET
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best_model.pkl")
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "wayfinder_cleaned.csv"
)

model = joblib.load(MODEL_PATH)

df = pd.read_csv(DATA_PATH)


# -----------------------------------
# 2. DATA CLEANING
# -----------------------------------

required_columns = [
    "dist_m",
    "time_s",
    "notraffic_s",
    "traffic_s",
    "querytime_min",
    "dayofweek",
    "mode"
]

df = df[required_columns].copy()

for column in required_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

df.dropna(inplace=True)

df = df[
    (df["dist_m"] > 0) &
    (df["time_s"] > 0) &
    (df["notraffic_s"] > 0) &
    (df["traffic_s"] > 0)
]

df = df[df["mode"] == 0]

MIN_DISTANCE = float(df["dist_m"].min())
MAX_DISTANCE = float(df["dist_m"].max())

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Minimum training distance:", MIN_DISTANCE)
print("Maximum training distance:", MAX_DISTANCE)


# -----------------------------------
# 3. HISTORICAL TRAFFIC RATIO
# -----------------------------------

def get_historical_ratio(querytime_min, dayofweek):

    same_day = df[
        df["dayofweek"] == dayofweek
    ]

    if len(same_day) == 0:
        same_day = df

    # Find records close to the selected departure time
    same_time = same_day[
        abs(
            same_day["querytime_min"] - querytime_min
        ) <= 60
    ]

    if len(same_time) > 0:
        sample = same_time
    else:
        sample = same_day

    # Select up to 100 records closest to departure time
    sample = sample.copy()

    sample["time_difference"] = abs(
        sample["querytime_min"] - querytime_min
    )

    sample = sample.nsmallest(
        100,
        "time_difference"
    )

    if len(sample) == 0:
        return 1.0, 0

    ratios = (
        sample["notraffic_s"] /
        sample["time_s"]
    )

    ratio = float(ratios.median())

    return ratio, len(sample)


# -----------------------------------
# 4. HEALTH CHECK API
# -----------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "success",
        "message": "WAYFINDER ML API is running",
        "total_records": len(df),
        "max_training_distance_km": round(
            MAX_DISTANCE / 1000,
            2
        )
    })


# -----------------------------------
# 5. MULTIPLE ROUTE PREDICTION API
# -----------------------------------

@app.route("/predict-multiple", methods=["POST"])
def predict_multiple():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                "error": "No input data received"
            }), 400

        routes = data.get("routes", [])

        querytime_min = float(
            data.get("querytime_min", 720)
        )

        dayofweek = int(
            data.get("dayofweek", 0)
        )

        if not routes:
            return jsonify({
                "error": "No routes received"
            }), 400

        # Get historical traffic ratio
        ratio, records_used = get_historical_ratio(
            querytime_min,
            dayofweek
        )

        results = []

        # -----------------------------------
        # PROCESS EACH ROUTE
        # -----------------------------------

        for index, route in enumerate(routes):

            distance_m = float(
                route.get("distance_m", 0)
            )

            duration_s = float(
                route.get("duration_s", 0)
            )

            if distance_m <= 0 or duration_s <= 0:
                continue

            # Estimate no-traffic duration
            no_traffic_s = duration_s * ratio

            # -----------------------------------
            # MACHINE LEARNING / OSRM FALLBACK
            # -----------------------------------

            if distance_m <= MAX_DISTANCE:

                # Use ML model within training range

                features = pd.DataFrame([{
                    "dist_m": distance_m,
                    "time_s": duration_s,
                    "notraffic_s": no_traffic_s,
                    "querytime_min": querytime_min,
                    "dayofweek": dayofweek,
                    "mode": 0
                }])

                predicted_time = float(
                    model.predict(features)[0]
                )

                prediction_source = "Machine Learning"

            else:

                # Use OSRM estimate outside training range

                predicted_time = duration_s / 60

                prediction_source = "OSRM Estimate"

            # -----------------------------------
            # VALIDATE PREDICTION
            # -----------------------------------

            if (
                not np.isfinite(predicted_time)
                or predicted_time <= 0
            ):
                continue

            # -----------------------------------
            # STORE ROUTE RESULT
            # -----------------------------------

            results.append({

                "route_number": index + 1,

                "distance_km": round(
                    distance_m / 1000,
                    2
                ),

                "osrm_duration_min": round(
                    duration_s / 60,
                    2
                ),

                "predicted_travel_time": round(
                    predicted_time,
                    2
                ),

                "unit": "minutes",

                "prediction_source": prediction_source,

                "historical_records_used": records_used,

                "outside_training_distance_range": (
                    distance_m > MAX_DISTANCE
                )

            })

        if not results:

            return jsonify({
                "error": "Could not generate route predictions"
            }), 400

        # -----------------------------------
        # SORT ROUTES BY TRAVEL TIME
        # -----------------------------------

        results.sort(
            key=lambda x: x["predicted_travel_time"]
        )

        recommended_route = results[0]

        # -----------------------------------
        # FINAL RESPONSE
        # -----------------------------------

        return jsonify({

            "status": "success",

            "routes": results,

            "recommended_route": recommended_route,

            "message": "Route predictions generated successfully"

        })

    except Exception as e:

        print("Prediction Error:", str(e))

        return jsonify({
            "error": str(e)
        }), 500


# -----------------------------------
# 6. RUN FLASK SERVER
# -----------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )