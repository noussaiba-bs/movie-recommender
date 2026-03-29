import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD

st.set_page_config(page_title="Mini Reco Films", page_icon="🎬", layout="wide")

@st.cache_data
def load_data():
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")
    return ratings, movies

@st.cache_resource
def build_model():
    ratings, movies = load_data()
    user_movie = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0)

    #on utilise SVD ici pour calculer en une fois la matrice complète de prédictions.
    #KNN est parfois plus précis sur ce dataset (meilleur RMSE/MAE), mais SVD est plus rapide
    #en production et permet de faire des recommandations en temps réel sans devoir recalculer les voisins à chaque fois.

    svd = TruncatedSVD(n_components=30, random_state=42)
    user_factors = svd.fit_transform(user_movie)
    movie_factors = svd.components_.T
    predicted = np.dot(user_factors, movie_factors.T)
    predicted_df = pd.DataFrame(predicted, index=user_movie.index, columns=user_movie.columns)
    return predicted_df, ratings, movies

def recommend(user_id, n=10):
    predicted_df, ratings, movies = build_model()
    rated = ratings[ratings["userId"] == user_id]["movieId"].tolist()
    preds = predicted_df.loc[user_id].drop(index=rated).sort_values(ascending=False).head(n)
    rec = movies[movies["movieId"].isin(preds.index)].copy()
    rec["predicted_rating"] = rec["movieId"].map(preds)
    return rec[["movieId", "title", "genres", "predicted_rating"]].sort_values("predicted_rating", ascending=False)

def main():
    st.title("Movie Recommender")
    st.write("Choisis un utilisateur, clique sur Entrée et obtiens des recommandations.")

    predicted_df, ratings, movies = build_model()

    user_id = st.selectbox("Utilisateur", sorted(ratings["userId"].unique()))
    n = st.slider("Nombre de recommandations", 3, 20, 8)

    if st.button("Recommander"):
        recs = recommend(user_id, n)
        if len(recs) == 0:
            st.warning("Aucun film disponible .") #cas rare
        else:
            st.dataframe(recs.reset_index(drop=True))

if __name__ == "__main__":
    main()