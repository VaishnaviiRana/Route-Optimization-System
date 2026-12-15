CONGESTION_PENALTY = {
    "Low": 0.0,
    "Medium": 0.5,
    "High": 1.0,
}


def compute_recommendation_scores(routes: list[dict], preference: str = "balanced") -> list[dict]:
    """
    Score and rank candidate routes using multi-criteria normalization
    (predicted travel time, distance, and congestion risk).
    """
    if not routes:
        return []

    weights_map = {
        "fastest": (0.80, 0.05, 0.15),
        "shortest": (0.20, 0.70, 0.10),
        "balanced": (0.60, 0.20, 0.20),
    }
    w_time, w_dist, w_cong = weights_map.get(preference, weights_map["balanced"])

    times = [r["predicted_travel_time"] for r in routes]
    dists = [r["distance_km"] for r in routes]
    min_t, max_t = min(times), max(times)
    min_d, max_d = min(dists), max(dists)

    scored = []
    for route in routes:
        norm_t = (route["predicted_travel_time"] - min_t) / (max_t - min_t) if max_t > min_t else 0.0
        norm_d = (route["distance_km"] - min_d) / (max_d - min_d) if max_d > min_d else 0.0
        norm_c = CONGESTION_PENALTY.get(route.get("congestion_level", "Medium"), 0.5)

        cost = (w_time * norm_t) + (w_dist * norm_d) + (w_cong * norm_c)
        score = round((1.0 - cost) * 100.0, 1)

        enriched = dict(route)
        enriched["recommendation_score"] = max(0.0, min(100.0, score))
        scored.append(enriched)

    scored.sort(key=lambda r: (-r["recommendation_score"], r["predicted_travel_time"]))
    return scored
