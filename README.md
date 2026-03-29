#  Movie Recommender - Système de Recommandation de Films

Un système de recommandation de films basé sur le **Collaborative Filtering** utilisant les algorithmes **SVD (Singular Value Decomposition)** et **KNN (K-Nearest Neighbors)**.

##  Résultats Clés

| Métrique | SVD | KNN |
|----------|-----|-----|
| **RMSE** | 0.9218 | 0.8945 |
| **MAE** | 0.7379 | 0.7098 |
| **Temps d'entraînement** | 0.78s | 2.34s |
| **Production** |  Déployé |  Trop lent |

**Conclusion :** SVD choisi pour la production (latence < 100ms) malgré une précision légèrement inférieure à KNN.

---

##  Structure du Projet

```
movie-recommender/
├── README.md                    # Ce fichier
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Fichiers à ignorer (Git)
├── app.py                       # Interface Streamlit
│
├── notebooks/
│   └── notebook.ipynb          # Notebook complet (EDA + Modèles)
│
├── data/
│   ├── movies.csv              # 1,682 films avec genres
│   └── ratings.csv             # 100,000 notes (943 utilisateurs)
│
├── models/                      # Modèles sauvegardés
│   ├── svd_recommender.pkl     # Modèle SVD entraîné
│   └── model_comparison.csv    # Métriques de comparaison
│
└── visualizations/ (optionnel)
    ├── exploratory_analysis.png
    ├── model_comparison.png
    └── user_recommendations.png
```

---

##  Installation Rapide

###  Cloner le Repo
```bash
git clone https://github.com/noussaiba-bs/movie-recommender.git
cd movie-recommender
```

###  Créer un Environnement Virtuel (Recommandé)
```bash
python -m venv venv
```

**Activation :**
- **Windows :** `venv\Scripts\activate`
- **Mac/Linux :** `source venv/bin/activate`

###  Installer les Dépendances
```bash
pip install -r requirements.txt
```

###  Lancer l'Application Streamlit
```bash
streamlit run app.py
```

##  Utilisation du Notebook

Pour voir le processus complet (EDA, entraînement, évaluation) :

```bash
jupyter notebook notebooks/notebook.ipynb
```

### Étapes du Notebook :
1. **Chargement des données** : Lecture de movies.csv et ratings.csv
2. **Exploration (EDA)** : Distributions, statistiques, visualisations
3. **Preprocessing** : Pivot table, split train/test (80/20)
4. **Modèle SVD** : Matrix factorization avec 50 composantes
5. **Modèle KNN** : User-based collaborative filtering (k=20)
6. **Évaluation** : Calcul RMSE, MAE, comparaison
7. **Demo** : Recommandations personnalisées pour un utilisateur
8. **Sauvegarde** : Export du modèle (pickle) et des métriques (CSV)

---



### SVD (Matrix Factorization)

**Idée :** Décomposer la matrice utilisateur-film (943×1682) en **facteurs latents** (50 composantes).

```
Matrice Originale          =    Facteurs Utilisateurs    ×    Facteurs Films
(943 utilisateurs)              (943 × 50)                     (50 × 1682)
(1682 films)
```

**Avantages :**
-  Rapide : prédiction en < 100ms
-  Scalable : fonctionne bien avec beaucoup de données
-  Découvre des patterns cachés (facteurs latents)

**Inconvénients :**
-  Moins précis que KNN sur la plupart des datasets

### KNN (User-Based)

**Idée :** Pour prédire la note d'un utilisateur U pour un film F :
1. Trouver les **k=20** utilisateurs les plus **similaires** à U
2. Estimer la note comme **moyenne pondérée** de leurs notes pour F
3. Poids = similarité cosinus

```
Prédiction = Σ(similarité × note) / Σ(similarité)
             pour les k voisins qui ont noté le film
```

**Avantages :**
-  Plus précis (RMSE 0.89 vs 0.92)
-  Recommandations explicables

**Inconvénients :**
-  Lent : O(n) pour chaque prédiction
-  Problème du cold start (nouveaux utilisateurs)

---



## Architecture Technique

### Stack Utilisé
- **Python 3.7**
- **Pandas** : manipulations de données
- **NumPy** : opérations mathématiques
- **Scikit-Learn** : SVD, KNN, métriques
- **Matplotlib / Seaborn** : visualisations
- **Streamlit** : interface web interactive
- **Pickle** : sérialisation du modèle



### Améliorations Futures 

1. **Hybrid Model** : Combiner SVD + contenu (genres, acteurs)
2. **Cold Start Problem** : Ajouter du contenu-based filtering pour nouveaux utilisateurs
3. **Temporal Dynamics** : Prendre en compte l'évolution des goûts dans le temps
4. **Deep Learning** : Utiliser des réseaux de neurones (Neural Collaborative Filtering)
5. **Grid Search** : Hyperparamètre tuning (n_components, k, etc.)
6. **A/B Testing** : Comparer avec des baselines (SVD implicit-feedback, LightFM)
7. **Fairness** : S'assurer que les recommandations ne sont pas biaisées

