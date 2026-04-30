#  Movie Recommender - Système de Recommandation de Films

A movie recommendation system based on **Collaborative Filtering** using **SVD (Singular Value Decomposition)** and **KNN (K-Nearest Neighbors)** algorithms.

##  Key results

| Metric | SVD | KNN |
|----------|-----|-----|
| **RMSE** | 0.9218 | 0.8945 |
| **MAE** | 0.7379 | 0.7098 |
| **Training time** | 0.78s | 2.34s |
| **Production** |  Deployed |  Very slow |

**Conclusion :** SVD chosen for production (latency < 100ms) despite slightly lower accuracy than KNN.

---

## Project Structure

```
movie-recommender/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                   # Files to ignore (Git)
├── app.py                       # Streamlit interface
│
├── notebooks/
│   └── notebook.ipynb          # Full notebook (EDA + Models)
│
├── data/
│   ├── movies.csv              # 1,682 movies with genres
│   └── ratings.csv             # 100,000 ratings (943 users)
│
├── models/                      # Saved models
│   ├── svd_recommender.pkl     # Trained SVD model
│   └── model_comparison.csv    # Comparison metrics
│
└── visualizations/ (optional)
    ├── exploratory_analysis.png
    ├── model_comparison.png
    └── user_recommendations.png
```

---

## Quick Installation

### Clone the Repo
```bash
git clone https://github.com/noussaiba-bs/movie-recommender.git
cd movie-recommender
```

### Create a Virtual Environment (Recommended)
```bash
python -m venv venv
```

**Activation:**
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit Application
```bash
streamlit run app.py
```

## Using the Notebook

To see the complete process (EDA, training, evaluation):

```bash
jupyter notebook notebooks/notebook.ipynb
```

### Notebook Steps:
1. **Data Loading:** Read movies.csv and ratings.csv
2. **Exploration (EDA):** Distributions, statistics, visualizations
3. **Preprocessing:** Pivot table, train/test split (80/20)
4. **SVD Model:** Matrix factorization with 50 components
5. **KNN Model:** User-based collaborative filtering (k=20)
6. **Evaluation:** Calculate RMSE, MAE, comparison
7. **Demo:** Personalized recommendations for a user
8. **Saving:** Export model (pickle) and metrics (CSV)

---



### SVD (Matrix Factorization)

**Idea:** Decompose the user-movie matrix (943×1682) into **latent factors** (50 components).

```
Original Matrix          =    User Factors    ×    Movie Factors
(943 users)                    (943 × 50)           (50 × 1682)
(1682 movies)
```

**Advantages:**
- Fast: prediction in < 100ms
- Scalable: works well with large data
- Discovers hidden patterns (latent factors)

**Disadvantages:**
- Less accurate than KNN on most datasets

### KNN (User-Based)

**Idea:** To predict user U's rating for movie F:
1. Find the **k=20** users most **similar** to U
2. Estimate rating as **weighted average** of their ratings for F
3. Weight = cosine similarity

```
Prediction = Σ(similarity × rating) / Σ(similarity)
             for the k neighbors who rated the movie
```

**Advantages:**
- More accurate (RMSE 0.89 vs 0.92)
- Explainable recommendations

**Disadvantages:**
- Slow: O(n) per prediction
- Cold start problem (new users)

---



## Technical Architecture

### Stack Used
- **Python 3.7**
- **Pandas:** data manipulation
- **NumPy:** mathematical operations
- **Scikit-Learn:** SVD, KNN, metrics
- **Matplotlib / Seaborn:** visualizations
- **Streamlit:** interactive web interface
- **Pickle:** model serialization

### Future Improvements

1. **Hybrid Model:** Combine SVD + content (genres, actors)
2. **Cold Start Problem:** Add content-based filtering for new users
3. **Temporal Dynamics:** Account for taste evolution over time
4. **Deep Learning:** Use neural networks (Neural Collaborative Filtering)
5. **Grid Search:** Hyperparameter tuning (n_components, k, etc.)
6. **A/B Testing:** Compare with baselines (SVD implicit-feedback, LightFM)
7. **Fairness** : S'assurer que les recommandations ne sont pas biaisées

