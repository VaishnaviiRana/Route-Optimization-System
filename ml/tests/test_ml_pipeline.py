import os
import sys
import unittest

import pandas as pd

ML_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)

from src.features import ENGINEERED_FEATURES, engineer_features, label_congestion
from src.recommender import compute_recommendation_scores
from app import app as flask_app


class TestMLPipeline(unittest.TestCase):
    def test_feature_engineering_columns_and_flags(self):
        raw = pd.DataFrame([{
            "dist_m": 5000.0,
            "time_s": 600.0,
            "notraffic_s": 500.0,
            "querytime_min": 540.0,  # 09:00 rush hour
            "dayofweek": 6,          # Sunday -> weekend
            "mode": 0,
        }])
        out = engineer_features(raw)
        for col in ENGINEERED_FEATURES:
            self.assertIn(col, out.columns)
        self.assertEqual(int(out.loc[0, "is_rush_hour"]), 1)
        self.assertEqual(int(out.loc[0, "is_weekend"]), 1)
        self.assertAlmostEqual(float(out.loc[0, "historical_delay_ratio"]), 1.2, places=3)

    def test_label_congestion_thresholds(self):
        labels = label_congestion(pd.Series([1.01, 1.10, 1.30]))
        self.assertEqual(labels.tolist(), ["Low", "Medium", "High"])

    def test_recommender_scoring_and_ranking(self):
        routes = [
            {"route_number": 1, "distance_km": 12.0, "predicted_travel_time": 25.0, "congestion_level": "High"},
            {"route_number": 2, "distance_km": 10.0, "predicted_travel_time": 18.0, "congestion_level": "Low"},
        ]
        ranked = compute_recommendation_scores(routes, preference="balanced")
        self.assertEqual(ranked[0]["route_number"], 2)
        self.assertGreater(ranked[0]["recommendation_score"], ranked[1]["recommendation_score"])

    def test_flask_health_and_predict_multiple(self):
        client = flask_app.test_client()

        health_res = client.get("/health")
        self.assertEqual(health_res.status_code, 200)
        health_data = health_res.get_json()
        self.assertEqual(health_data["status"], "success")
        self.assertTrue(health_data["classifier_loaded"])

        pred_res = client.post("/predict-multiple", json={
            "routes": [
                {"distance_m": 4500, "duration_s": 620},
                {"distance_m": 6100, "duration_s": 780},
            ],
            "querytime_min": 540,
            "dayofweek": 1,
            "preference": "balanced",
        })
        self.assertEqual(pred_res.status_code, 200)
        pred_data = pred_res.get_json()
        self.assertEqual(pred_data["status"], "success")
        self.assertEqual(len(pred_data["routes"]), 2)
        for route in pred_data["routes"]:
            self.assertIn("congestion_level", route)
            self.assertIn("recommendation_score", route)
            self.assertIn(route["congestion_level"], ["Low", "Medium", "High"])


if __name__ == "__main__":
    unittest.main()
