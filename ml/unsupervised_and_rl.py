import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.features import engineer_features


def run_clustering_and_pca():
    print("=" * 60)
    print("     WAYFINDER - PCA & UNSUPERVISED CLUSTERING")
    print("=" * 60)

    data_path = os.path.join(BASE_DIR, "data", "wayfinder_cleaned.csv")
    df = pd.read_csv(data_path)
    df = df[
        (df["dist_m"] > 0)
        & (df["time_s"] > 0)
        & (df["notraffic_s"] > 0)
        & (df["traffic_s"] > 0)
    ].copy()

    df = engineer_features(df)
    df["actual_delay_ratio"] = (df["traffic_s"] / df["notraffic_s"]).clip(0.5, 5.0)

    cluster_cols = [
        "dist_m",
        "notraffic_s",
        "actual_delay_ratio",
        "time_sin",
        "time_cos",
        "is_rush_hour",
        "freeflow_speed_kmh",
    ]

    sample_df = df.sample(n=min(4000, len(df)), random_state=42).copy()
    X_scaled = StandardScaler().fit_transform(sample_df[cluster_cols])

    # PCA for dimensionality reduction & 2D visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(
        f"PCA Explained Variance Ratio: PC1={pca.explained_variance_ratio_[0]:.3f}, "
        f"PC2={pca.explained_variance_ratio_[1]:.3f}"
    )

    clustering_results = []

    # 1. K-Means (k=3)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(X_scaled)
    km_sil = float(silhouette_score(X_scaled, km_labels))
    clustering_results.append({
        "Algorithm": "K-Means (k=3)",
        "Clusters_Found": len(set(km_labels)),
        "Noise_Points": 0,
        "Silhouette_Score": km_sil,
    })

    # 2. Hierarchical (Agglomerative) Clustering
    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)
    agg_sil = float(silhouette_score(X_scaled, agg_labels))
    clustering_results.append({
        "Algorithm": "Hierarchical (Ward, k=3)",
        "Clusters_Found": len(set(agg_labels)),
        "Noise_Points": 0,
        "Silhouette_Score": agg_sil,
    })

    # 3. DBSCAN
    dbscan = DBSCAN(eps=1.1, min_samples=15)
    db_labels = dbscan.fit_predict(X_scaled)
    non_noise_mask = db_labels != -1
    unique_db = set(db_labels[non_noise_mask])
    if len(unique_db) >= 2:
        db_sil = float(silhouette_score(X_scaled[non_noise_mask], db_labels[non_noise_mask]))
    else:
        db_sil = float("nan")

    clustering_results.append({
        "Algorithm": "DBSCAN (eps=1.1)",
        "Clusters_Found": len(unique_db),
        "Noise_Points": int((db_labels == -1).sum()),
        "Silhouette_Score": db_sil,
    })

    results_df = pd.DataFrame(clustering_results)
    results_df.to_csv(os.path.join(BASE_DIR, "clustering_comparison.csv"), index=False)
    print("\nClustering Comparison:")
    print(results_df.round(4).to_string(index=False))

    # Plot 2D PCA projection colored by K-Means clusters
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=km_labels, cmap="viridis", alpha=0.65, s=18)
    plt.colorbar(scatter, label="K-Means Cluster")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    plt.title("Route & Traffic Regimes (PCA + K-Means Clustering)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "pca_clusters.png"), dpi=200)
    plt.close()
    print("Saved clustering_comparison.csv and pca_clusters.png!")


def run_q_learning_routing_demo():
    print("\n" + "=" * 60)
    print("     WAYFINDER - REINFORCEMENT LEARNING (Q-LEARNING DEMO)")
    print("=" * 60)

    # Directed road network graph: node -> {neighbor: base_travel_minutes}
    # Node 0 = Origin, Node 5 = Destination
    nodes = ["Origin", "Junction_A", "Junction_B", "Highway_C", "City_D", "Destination"]
    goal = 5
    road_graph = {
        0: {1: 6.0, 2: 8.0},
        1: {3: 5.0, 4: 9.0},
        2: {3: 7.0, 4: 4.0},
        3: {5: 5.0, 4: 3.0},
        4: {5: 4.0},
        5: {},
    }

    rng = np.random.default_rng(42)
    num_states = len(nodes)
    q_table = np.zeros((num_states, num_states))

    alpha = 0.2
    gamma = 0.95
    epsilon = 0.25
    episodes = 400
    episode_costs = []

    for _ in range(episodes):
        state = 0
        total_minutes = 0.0
        steps = 0

        while state != goal and steps < 15:
            valid_actions = list(road_graph[state].keys())
            if not valid_actions:
                break

            if rng.random() < epsilon:
                action = int(rng.choice(valid_actions))
            else:
                q_vals = [q_table[state, a] for a in valid_actions]
                action = valid_actions[int(np.argmax(q_vals))]

            # Stochastic traffic delay on each road segment
            base_time = road_graph[state][action]
            traffic_jitter = float(rng.uniform(0.85, 1.25))
            seg_time = base_time * traffic_jitter

            reward = -seg_time + (25.0 if action == goal else 0.0)
            next_actions = list(road_graph[action].keys())
            max_next_q = max((q_table[action, na] for na in next_actions), default=0.0)

            q_table[state, action] += alpha * (reward + gamma * max_next_q - q_table[state, action])
            state = action
            total_minutes += seg_time
            steps += 1

        episode_costs.append(total_minutes)

    # Extract greedy optimal policy from Origin to Destination
    policy_path = [nodes[0]]
    curr = 0
    while curr != goal and len(policy_path) <= num_states:
        actions = list(road_graph[curr].keys())
        best_next = max(actions, key=lambda a: q_table[curr, a])
        policy_path.append(nodes[best_next])
        curr = best_next

    print("Learned Optimal Policy Path:", " -> ".join(policy_path))

    # Plot smoothed episode travel time convergence
    window = 20
    rolling = pd.Series(episode_costs).rolling(window=window, min_periods=1).mean()
    plt.figure(figsize=(8, 4.5))
    plt.plot(episode_costs, alpha=0.25, label="Episode Travel Time")
    plt.plot(rolling, linewidth=2, label=f"{window}-Episode Moving Average")
    plt.xlabel("Training Episode")
    plt.ylabel("Simulated Travel Time (minutes)")
    plt.title("Q-Learning Route Optimization Convergence")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "rl_route_policy.png"), dpi=200)
    plt.close()
    print("Saved rl_route_policy.png!")


if __name__ == "__main__":
    run_clustering_and_pca()
    run_q_learning_routing_demo()
