import streamlit as st
from pymongo import MongoClient
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommendation System")
st.markdown("Smart recommendations powered by MongoDB + Machine Learning")

# -----------------------------
# CONNECT TO MONGODB
# -----------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["movie_db"]

movies = db["movies"]
ratings = db["ratings"]

# -----------------------------
# LOAD DATA
# -----------------------------
ratings_data = list(ratings.find({}, {"_id": 0}))
movies_data = list(movies.find({}, {"_id": 0}))

df = pd.DataFrame(ratings_data)
movies_df = pd.DataFrame(movies_data)

# -----------------------------
# SIDEBAR CONTROLS
# -----------------------------
st.sidebar.header("⚙️ Controls")

user_id = st.sidebar.slider("Select User ID", 1, 100, 1)

# -----------------------------
# USER-MOVIE MATRIX
# -----------------------------
user_movie_matrix = df.pivot_table(
    index='user_id',
    columns='movie_id',
    values='rating'
).fillna(0)

# -----------------------------
# SIMILARITY
# -----------------------------
similarity = cosine_similarity(user_movie_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

# -----------------------------
# RECOMMEND FUNCTION
# -----------------------------
def recommend_movies(user_id):
    similar_users = similarity_df[user_id].sort_values(ascending=False)[1:6]

    recommended_movies = set()

    for sim_user in similar_users.index:
        movies_seen = df[df['user_id'] == sim_user]['movie_id']
        recommended_movies.update(movies_seen)

    user_movies = df[df['user_id'] == user_id]['movie_id']
    recommended_movies = recommended_movies - set(user_movies)

    movie_titles = []
    for movie_id in list(recommended_movies)[:10]:
        movie = movies.find_one({"movie_id": movie_id})
        movie_titles.append(movie["title"])

    return movie_titles

# -----------------------------
# DISPLAY RECOMMENDATIONS
# -----------------------------
st.subheader("🎯 Recommended Movies")

if st.button("Get Recommendations"):
    recs = recommend_movies(user_id)

    if recs:
        for movie in recs:
            st.success(f"👉 {movie}")
    else:
        st.warning("No recommendations found")

# -----------------------------
# VISUALIZATION 1: TOP MOVIES
# -----------------------------
st.subheader("📊 Most Popular Movies")

movie_counts = df['movie_id'].value_counts().head(10)

movie_names = []
for movie_id in movie_counts.index:
    movie = movies.find_one({"movie_id": movie_id})
    movie_names.append(movie["title"])

fig = plt.figure()
plt.bar(movie_names, movie_counts.values)
plt.xticks(rotation=45)
plt.xlabel("Movies")
plt.ylabel("Number of Ratings")
plt.title("Top 10 Most Rated Movies")

st.pyplot(fig)

# -----------------------------
# VISUALIZATION 2: USER ACTIVITY
# -----------------------------
st.subheader("👤 User Activity Distribution")

user_counts = df['user_id'].value_counts()

fig2 = plt.figure()
plt.hist(user_counts.values, bins=10)
plt.xlabel("Number of Ratings per User")
plt.ylabel("Users")
plt.title("User Activity")

st.pyplot(fig2)

# -----------------------------
# DATA PREVIEW
# -----------------------------
st.subheader("📄 Sample Data")

col1, col2 = st.columns(2)

with col1:
    st.write("Movies Data")
    st.dataframe(movies_df.head())

with col2:
    st.write("Ratings Data")
    st.dataframe(df.head())