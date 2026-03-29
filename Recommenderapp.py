import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Load Dataset
# -------------------------------
movies = pd.read_csv(r"C:\Users\DELL\Downloads\IMDB-Movie-Data.csv")

# Select correct columns from YOUR dataset
movies = movies[['Title', 'Genre', 'Description']]

# Rename for simplicity
movies.rename(columns={
    'Title': 'title',
    'Genre': 'genres',
    'Description': 'overview'
}, inplace=True)

movies.dropna(inplace=True)

# -------------------------------
# Combine features
# -------------------------------
movies['tags'] = movies['overview'] + " " + movies['genres']

# -------------------------------
# Convert text → numbers
# -------------------------------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

# -------------------------------
# Similarity
# -------------------------------
similarity = cosine_similarity(vectors)

# -------------------------------
# Recommendation function
# -------------------------------
def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = similarity[index]

    movie_list = sorted(list(enumerate(distances)),
                        reverse=True,
                        key=lambda x: x[1])[1:6]

    return [movies.iloc[i[0]].title for i in movie_list]

# -------------------------------
# 🎬 UI (Clean + Simple)
# -------------------------------

st.set_page_config(page_title="AI Movies and Series Recommender", layout="wide")

st.title("🎬 AI Movies and Series Recommender")
st.markdown("Get personalized movie and series suggestions 🍿")

selected_movie = st.selectbox(
    "Choose a movie/series",
    movies['title'].values
)

if st.button("✨ Recommend"):

    recommendations = recommend(selected_movie)

    st.subheader("🔥 You might also like:")

    cols = st.columns(5)

    for i, movie in enumerate(recommendations):
        with cols[i]:
            st.write(f"🎥 {movie}")
            st.caption("Similar genre & storyline")