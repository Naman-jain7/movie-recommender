# Movie Recommender System

## 🎯 Problem Statement

A content-based movie recommendation system that suggests similar movies based on movie overviews, genres, and taglines using TF-IDF vectorization and cosine similarity. The system integrates with The Movie Database (TMDB) API to provide posters, movie details, and additional genre-based recommendations.

## 💡 Demo / Usage

### Run FastAPI Server

```bash
uvicorn main:app --port 8082 --reload
```

---

### Run Streamlit Server

```bash
streamlit run app.py --server.port 8081
```

## ✨ Features

- **Content-Based Recommendations**: Find similar movies using TF-IDF vectorization on movie overviews, genres, and taglines
- **Genre-Based Recommendations**: Discover movies in the same genre via TMDB API
- **Real-Time Search**: Search movies by keyword with autocomplete suggestions
- **Home Feed**: Browse trending, popular, top-rated, upcoming, and now-playing movies
- **Movie Details**: View comprehensive movie information including posters, backdrops, overviews, and release dates
- **Interactive UI**: Modern Streamlit interface with poster grids and easy navigation

---

## 📁 Project Structure

```
Movie-Recommender/
├── app.py                 # Streamlit frontend application
├── main.py                # FastAPI backend server
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables
├── models/                # Pre-trained model files
│   ├── df.pkl             # Movie DataFrame
│   ├── indices.pkl        # Title to index mapping
│   ├── tfidf.pkl          # TF-IDF vectorizer
│   └── tfidf_matrix.pkl  # Pre-computed TF-IDF matrix
├── data/
│   └── movies_metadata.csv # Raw movie dataset
└── notebooks/
    └── main.ipynb         # Model training notebook
```

---

## 🔄 Pipeline Overview

1. **Data Preprocessing**: Load movie metadata, clean data, handle missing values
2. **Feature Engineering**: Combine overview, genres, and tagline into a single "tags" field
3. **Text Processing**: Lowercase, remove special characters, remove stopwords, lemmatize
4. **TF-IDF Vectorization**: Convert text to numerical vectors using TF-IDF with max 50,000 features and bigrams
5. **Similarity Computation**: Calculate cosine similarity between movie vectors
6. **API Integration**: Serve recommendations via FastAPI with TMDB for posters and details

---

## 🧠 Model Details

- **Algorithm**: TF-IDF Vectorization + Cosine Similarity
- **Vectorizer**: `TfidfVectorizer` from scikit-learn
- **Parameters**: 
  - `max_features`: 50,000
  - `ngram_range`: (1, 2) - unigrams and bigrams
  - `stop_words`: english
- **Text Preprocessing**: 
  - Lowercase conversion
  - Special character removal (regex: `[^a-zA-Z\s]`)
  - Stopword removal (NLTK)
  - Lemmatization (WordNetLemmatizer)
- **Dataset**: ~45,000 movies from movies_metadata.csv

---

## 🔍 Explainability

- **TF-IDF Recommendations**: Movies are recommended based on textual similarity of their combined tags (overview + genres + tagline). The cosine similarity score indicates how similar two movies are (0 = no similarity, 1 = identical)
- **Genre Recommendations**: Uses TMDB's discover API to find popular movies matching the primary genre of the selected movie
- **Score Display**: TF-IDF recommendations include similarity scores to help users understand the relevance of each suggestion

---

## 🔌 API / System Interaction

### FastAPI Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint |
| `/health` | GET | Health check |
| `/home` | GET | Home feed (trending/popular/top_rated/upcoming/now_playing) |
| `/tmdb/search` | GET | Search movies by keyword |
| `/movie/id/{tmdb_id}` | GET | Get movie details by TMDB ID |
| `/recommend/genre` | GET | Get genre-based recommendations |
| `/recommend/tfidf` | GET | Get TF-IDF based recommendations |
| `/movie/search` | GET | Bundle: details + TF-IDF recs + Genre recs |

### Streamlit UI Flow
1. **Home View**: Browse movies by category or search by keyword
2. **Search**: Type a movie name for autocomplete suggestions
3. **Select**: Click a movie to view details
4. **Details View**: See movie info and get recommendations

---

## 🛠️ Installation
```bash
git clone <repo-url>
cd movie-recommender

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```
Set up environment variables (`.env`):
```bash
TMDB_API_KEY=your_tmdb_api_key
TMDB_BASE=http://api.tmdb.org/3
TMDB_IMG_500=https://image.tmdb.org/t/p/w500
API_BASE=http://127.0.0.1:8082
```
Get a free TMDB API key from https://www.themoviedb.org/settings/api

---

## 🧰 Tech Stack

- **Backend**: FastAPI, Uvicorn
- **Frontend**: Streamlit
- **ML/NLP**: scikit-learn, TF-IDF, NLTK (stopwords, lemmatization)
- **Data**: Pandas, NumPy
- **API**: TMDB API (The Movie Database)
- **MLOps**: DVC (Data Version Control), MLflow, DagsHub

---

## 🚀 Future Work

- Add collaborative filtering for user-based recommendations
- Implement hybrid recommender combining content-based and collaborative filtering
- Add user ratings and personalized recommendations
- Deploy to cloud (AWS/GCP/Heroku)
- Add movie trailers and video previews
- Implement watchlist functionality

---
