import ast
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- CONFIGURATION & PATHS ---
DATA_DIR = Path("data")
MODEL_DIR = Path("models")
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TMDB_API_KEY = "2ad98fc3dcfc4653cadcd74fdc734184"
PLACEHOLDER_POSTER = "https://placehold.co/300x450?text=No+Poster"

DATA_FILES = {
    "tmdb_5000_movies.csv": (
        "https://raw.githubusercontent.com/vamshi121/"
        "TMDB-5000-Movie-Dataset/main/tmdb_5000_movies.csv"
    ),
    "tmdb_5000_credits.csv": (
        "https://raw.githubusercontent.com/harshitcodes/"
        "tmdb_movie_data_analysis/master/tmdb-5000-movie-dataset/"
        "tmdb_5000_credits.csv"
    ),
}

# --- 1. DATA DOWNLOAD ---
def download_data():
    """Fetch the TMDB 5000 dataset from a public GitHub mirror."""
    for filename, url in DATA_FILES.items():
        dest = DATA_DIR / filename
        if dest.exists():
            continue
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            dest.write_bytes(response.content)
        except requests.RequestException as e:
            st.error(f"Failed to download data file {filename}. Please check your connection.")
            raise e

# --- 2. PREPROCESSING & MODEL BUILDING ---
def parse_names(text, limit=None):
    try:
        items = ast.literal_eval(text) if isinstance(text, str) else []
    except (ValueError, SyntaxError):
        return []
    names = [item.get("name", "") for item in items if isinstance(item, dict)]
    return names[:limit] if limit else names


def get_director(crew_text):
    try:
        crew = ast.literal_eval(crew_text) if isinstance(crew_text, str) else []
    except (ValueError, SyntaxError):
        return []
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            return [member.get("name", "")]
    return []


def clean_token(token):
    return token.replace(" ", "").lower()


def build_model():
    movies_raw = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
    credits_raw = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")
    credits_raw = credits_raw.rename(columns={"movie_id": "id"})
    df = movies_raw.merge(credits_raw[["id", "cast", "crew"]], on="id")

    df = df.dropna(subset=["overview"]).reset_index(drop=True)
    df["genres_list"] = df["genres"].apply(parse_names)
    df["keywords_list"] = df["keywords"].apply(parse_names)
    df["cast_list"] = df["cast"].apply(lambda x: parse_names(x, limit=3))
    df["director_list"] = df["crew"].apply(get_director)
    df["overview_tokens"] = df["overview"].apply(lambda x: x.split())

    def combine(row):
        return " ".join(
            row["overview_tokens"]
            + [clean_token(g) for g in row["genres_list"]]
            + [clean_token(k) for k in row["keywords_list"]]
            + [clean_token(c) for c in row["cast_list"]]
            + [clean_token(d) for d in row["director_list"]]
        )

    df["tags"] = df.apply(combine, axis=1)
    movies = df[["id", "title", "genres_list", "overview", "vote_average", "tags"]].copy()
    movies.reset_index(drop=True, inplace=True)

    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["tags"])
    similarity = cosine_similarity(tfidf_matrix).astype(np.float32)

    return movies, similarity


@st.cache_resource(show_spinner=False)
def load_or_build_model():
    movies_path = MODEL_DIR / "movies.pkl"
    similarity_path = MODEL_DIR / "similarity.pkl"

    if movies_path.exists() and similarity_path.exists():
        with open(movies_path, "rb") as f:
            movies = pickle.load(f)
        with open(similarity_path, "rb") as f:
            similarity = pickle.load(f)
        return movies, similarity

    download_data()
    movies, similarity = build_model()

    with open(movies_path, "wb") as f:
        pickle.dump(movies, f)
    with open(similarity_path, "wb") as f:
        pickle.dump(similarity, f)

    return movies, similarity

# --- 3. RECOMMENDATION LOGIC ---
def recommend(movie_title, movies, similarity, top_n=5):
    matches = movies[movies["title"] == movie_title]
    if matches.empty:
        return []
    idx = matches.index[0]
    scores = sorted(enumerate(similarity[idx]), key=lambda x: x[1], reverse=True)[1: top_n + 1]

    results = []
    for i, score in scores:
        row = movies.iloc[i]
        results.append({
            "title": row["title"],
            "id": row["id"],
            "score": round(float(score), 3),
            "genres": ", ".join(row["genres_list"]) if row["genres_list"] else "—",
            "overview": row["overview"],
        })
    return results


@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    if not TMDB_API_KEY:
        return PLACEHOLDER_POSTER
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        poster_path = response.json().get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException:
        pass
    return PLACEHOLDER_POSTER

# --- 4. STREAMLIT UI SETUP ---
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.title("🎬 Content-Based Movie Recommendation System")
st.caption(
    "TF-IDF vectorization + Cosine Similarity over the TMDB 5000 dataset. "
    "Pick a movie you like and get similar recommendations based on plot, "
    "genre, keywords, cast, and director."
)

# --- INITIALIZATION GUARD (Prevents Blank Screens) ---
status_container = st.empty()
with status_container.container():
    st.info("⚙️ Loading ML model artifacts and datasets... Please wait (this can take up to a minute on the first run).")
    movies, similarity = load_or_build_model()
status_container.empty() # Clear indicator after processing completes

# --- MAIN UI ---
if not TMDB_API_KEY:
    st.info(
        "No TMDB_API_KEY set — showing placeholder posters. "
        "Get a free key at themoviedb.org/settings/api and set it as an "
        "environment variable to display real posters.",
        icon="ℹ️",
    )

with st.sidebar:
    st.header("Options")
    top_n = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)
    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Text metadata features are combined into single engine profiles.\n"
        "2. TF-IDF ranks key tokens on dataset weight parameters.\n"
        "3. Cosine Similarity handles angular distance comparisons.\n"
        "4. High matching profiles are returned cleanly."
    )

movie_titles = sorted(movies["title"].unique())
selected_movie = st.selectbox("Choose a movie you like:", movie_titles)

if st.button("Get Recommendations", type="primary"):
    with st.spinner("Computing similarity rankings..."):
        results = recommend(selected_movie, movies, similarity, top_n=top_n)

    if not results:
        st.warning("No recommendations found for that title.")
    else:
        st.subheader(f"Because you liked *{selected_movie}*")
        cols = st.columns(len(results))
        for col, rec in zip(cols, results):
            with col:
                st.image(fetch_poster(rec["id"]), use_container_width=True)
                st.markdown(f"**{rec['title']}**")
                st.caption(f"Similarity: {rec['score']}")
                st.caption(rec["genres"])
                with st.expander("Overview"):
                    st.write(rec["overview"])