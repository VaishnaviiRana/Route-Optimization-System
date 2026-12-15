# WAYFINDER — Route Optimization System

WAYFINDER is a full-stack AI/ML route optimization web application that finds alternative driving routes between any two locations, predicts realistic traffic-adjusted travel times and congestion levels using trained Machine Learning models, and ranks routes based on user priority.

---

## Architecture & Tech Stack

* **Frontend:** HTML5, CSS3, Vanilla JavaScript, [Leaflet.js](https://leafletjs.com/), OpenStreetMap Nominatim (geocoding), and OSRM (alternative route geometry)
* **Backend API:** Node.js + Express.js (`backend/`)
* **ML Service:** Python + Flask + scikit-learn + pandas + NumPy + joblib (`ml/`)

```text
Frontend (index.html / script.js)
   ├── Nominatim API ──► Coordinates
   ├── OSRM API      ──► Candidate Routes (distance, duration, GeoJSON)
   └── Express API   ──► Flask ML API (/predict-multiple)
                            ├── Regression Model (Travel Time)
                            ├── Classification Model (Low/Medium/High Congestion)
                            └── Multi-Criteria Route Recommender (Score 0-100)
```

---

## Machine Learning & AI Coverage

### 1. Data Pre-processing & Feature Engineering ([ml/src/features.py](ml/src/features.py))
* Missing value imputation (`SimpleImputer`), duplicate removal, outlier filtering (`dist_m > 0`, `traffic_s > 0`)
* Cyclical time encoding (`time_sin`, `time_cos`), peak-hour indicator (`is_rush_hour`), `is_weekend`, `historical_delay_ratio`, and `freeflow_speed_kmh`
* Automated feature selection using `SelectKBest` (`f_regression` in [ml/train_real_model.py](ml/train_real_model.py))
* Leak-free train/test splitting via `GroupShuffleSplit` on `tripid`

### 2. Supervised Learning — Regression & Validation ([ml/train_real_model.py](ml/train_real_model.py))
Trained on `120,000` trips and evaluated on `108,274` held-out trips (`ml/model_comparison.csv` & `ml/cv_results.csv`):

| Model | MAE (min) | MSE | RMSE (min) | R² | 5-Fold GroupKFold CV RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 1.330 | 5.761 | 2.400 | 0.9628 | 2.4225 ± 0.0341 |
| Polynomial Regression (`deg=2`) | 0.950 | 3.035 | 1.742 | 0.9804 | 1.7727 ± 0.0295 |
| **Random Forest Regressor** | **0.896** | **3.025** | **1.739** | **0.9805** | **1.8320 ± 0.0335** |

Includes a **Bias-Variance / Overfitting vs. Underfitting** curve (`ml/bias_variance_curve.png`).

### 3. Supervised Learning — Congestion Classification ([ml/train_classifier.py](ml/train_classifier.py))
Classifies routes into **Low**, **Medium**, or **High** congestion (derived from `traffic_s / notraffic_s` without target leakage):

| Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.7153** | **0.7126** | **0.7153** | **0.7138** |
| Support Vector Machine (RBF) | 0.7093 | 0.7066 | 0.7093 | 0.7078 |
| Decision Tree | 0.6889 | 0.6896 | 0.6889 | 0.6891 |
| K-Nearest Neighbors | 0.6810 | 0.6695 | 0.6810 | 0.6723 |
| Logistic Regression | 0.6677 | 0.6586 | 0.6677 | 0.6614 |
| Naïve Bayes | 0.6159 | 0.6395 | 0.6159 | 0.6198 |

Outputs confusion matrix (`ml/confusion_matrix.png`) and 5-fold `GroupKFold` CV (`F1 = 0.7106 ± 0.0052`).

### 4. Unsupervised Learning, PCA & Reinforcement Learning ([ml/unsupervised_and_rl.py](ml/unsupervised_and_rl.py))
* **PCA:** 2D projection (`PC1 = 33.1%`, `PC2 = 20.2%` explained variance) visualized in `ml/pca_clusters.png`
* **Clustering Comparison (Silhouette Score):**
  * K-Means (`k=3`): `0.2279`
  * Hierarchical (`Ward, k=3`): `0.2248`
  * DBSCAN (`eps=1.1`): `0.3632` (4 clusters)
* **Reinforcement Learning (Q-Learning Prototype):** Models a vehicle agent navigating a stochastic road network (`ml/rl_route_policy.png`) using travel-time rewards and Q-value updates.

### 5. Interactive Notebook
* Open `ml/notebooks/wayfinder_ml_analysis.ipynb` in VS Code or Google Colab for interactive EDA and plots.

---

## AI Fundamentals, Limitations & Ethics

* **AI Classification:** WAYFINDER is a **Narrow AI** system designed specifically for route travel-time estimation and congestion prediction.
* **Well-Posed Learning Problem:**
  * **Task (T):** Predict traffic-adjusted travel time and congestion risk for candidate driving routes.
  * **Performance (P):** Regression MAE/RMSE/R² and Classification Accuracy/F1-Score.
  * **Experience (E):** Historical trip records (`ml/data/wayfinder_cleaned.csv`).
* **Limitations:** Routes exceeding the maximum training distance fall back to OSRM base estimates (`outside_training_distance_range = true`). Predictions reflect historical patterns and do not ingest live accident feeds.
* **Ethical Considerations & Future Trends:** Trip datasets can carry geographic sampling bias across urban vs. rural regions and must avoid storing personally identifiable GPS trajectories. Future extensions include live V2X sensor fusion and Generative AI natural-language route explanations.

---

## Local Setup & Running in VS Code

### 1. Install Dependencies
```bash
# Backend
cd backend
npm install

# ML Service
cd ../ml
pip install -r requirements.txt
```

### 2. Generate Trained Models (Required Once)
`ml/best_model.pkl` is excluded from Git due to GitHub file size limits. Generate it locally before starting the Flask server:
```bash
cd ml
python train_real_model.py
python train_classifier.py
```

### 3. Start Servers
* **In VS Code:** Press **F5** and select **`WAYFINDER Full Stack (ML + Backend)`** (configured in `.vscode/launch.json`), then open `frontend/index.html` with Live Server.
* **Or via terminal:**
  ```bash
  # Terminal 1 (Flask ML API on :5000)
  cd ml && python app.py

  # Terminal 2 (Express Backend on :3000)
  cd backend && npm start
  ```

### 4. Run Tests
```bash
python -m unittest discover -s ml/tests -v
npm --prefix backend test
```
