"""
app.py
------
CineMatch Flask backend.
Serves the frontend HTML files AND provides the JSON API.
"""

import os
import re
from collections import Counter

import requests as http_requests
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.security import check_password_hash, generate_password_hash

from models import Movie, Rating, User, db
from recommender import get_recommendations, is_model_ready

# ---------------------------------------------------------------------------
# App setup — point Flask at the frontend folder for static files
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_FRONTEND_DIR = os.path.join(_BASE_DIR, "..", "frontend")
_DB_PATH = os.path.join(_BASE_DIR, "cinematch.db")

app = Flask(__name__, static_folder=_FRONTEND_DIR, static_url_path="")
CORS(app)  # allow all origins

app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{_DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

# Create tables on startup
with app.app_context():
    db.create_all()


# ---------------------------------------------------------------------------
# Frontend routes — serve HTML pages from the frontend/ folder
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(_FRONTEND_DIR, "index.html")

@app.route("/home")
def home():
    return send_from_directory(_FRONTEND_DIR, "home.html")

@app.route("/recommendations")
def recommendations():
    return send_from_directory(_FRONTEND_DIR, "recommendations.html")

@app.route("/<path:filename>")
def static_files(filename):
    """Serve any other static file (CSS, JS, images) from the frontend folder."""
    return send_from_directory(_FRONTEND_DIR, filename)


# ---------------------------------------------------------------------------
# TMDB Poster API
# ---------------------------------------------------------------------------
# Paste your TMDB API key here after getting it from https://www.themoviedb.org
TMDB_API_KEY = "9bd218ab1929be49d5d8f5c668b1a5f6"
TMDB_BASE    = "https://api.themoviedb.org/3"
TMDB_IMG     = "https://image.tmdb.org/t/p/w500"

# Simple in-memory cache so we don't hit TMDB on every page load
_poster_cache: dict = {}


def _clean_title(raw: str) -> tuple:
    """
    Extract a clean search title and year from MovieLens format.
    e.g. 'Toy Story (1995)' → ('Toy Story', '1995')
         'Dr. Strangelove... (1964)' → ('Dr. Strangelove', '1964')
    """
    match = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", raw.strip())
    if match:
        return match.group(1).strip(), match.group(2)
    return raw.strip(), ""


@app.route("/poster/<int:movie_id>")
def get_poster(movie_id):
    """Return a TMDB poster URL for a given movie ID."""
    if TMDB_API_KEY == "YOUR_TMDB_API_KEY_HERE":
        return jsonify({"poster_url": None, "error": "TMDB API key not set"}), 200

    # Return cached result if available
    if movie_id in _poster_cache:
        return jsonify({"poster_url": _poster_cache[movie_id]})

    movie = Movie.query.get(movie_id)
    if not movie:
        return jsonify({"poster_url": None}), 404

    title, year = _clean_title(movie.title)

    try:
        params = {"api_key": TMDB_API_KEY, "query": title, "language": "en-US"}
        if year:
            params["year"] = year

        resp = http_requests.get(
            f"{TMDB_BASE}/search/movie", params=params, timeout=5
        )
        data = resp.json()
        results = data.get("results", [])

        poster_url = None
        if results and results[0].get("poster_path"):
            poster_url = TMDB_IMG + results[0]["poster_path"]

        _poster_cache[movie_id] = poster_url
        return jsonify({"poster_url": poster_url})

    except Exception as exc:
        return jsonify({"poster_url": None, "error": str(exc)}), 200


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _genre_list(genres_str: str) -> list:
    """Split a comma-separated genres string into a list."""
    if not genres_str:
        return []
    return [g.strip() for g in genres_str.split(",") if g.strip()]


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------
@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(force=True)
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({"error": "Username already taken."}), 400

    hashed = generate_password_hash(password)
    user = User(username=username, password=hashed)
    db.session.add(user)
    db.session.commit()

    return jsonify({"message": "Account created successfully.", "user_id": user.id}), 201


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(force=True)
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    user = User.query.filter_by(username=username).first()
    if not user or not check_password_hash(user.password, password):
        return jsonify({"error": "Invalid username or password."}), 401

    return jsonify({"user_id": user.id, "username": user.username}), 200


# ---------------------------------------------------------------------------
# Movies
# ---------------------------------------------------------------------------
@app.route("/movies", methods=["GET"])
def get_movies():
    page = int(request.args.get("page", 1))
    genre = request.args.get("genre", "All").strip()
    search = request.args.get("search", "").strip()
    per_page = 20

    query = Movie.query

    if search:
        query = query.filter(Movie.title.ilike(f"%{search}%"))

    if genre and genre.lower() != "all":
        query = query.filter(Movie.genres.ilike(f"%{genre}%"))

    total = query.count()
    pages = max(1, (total + per_page - 1) // per_page)
    page = max(1, min(page, pages))

    movies = query.offset((page - 1) * per_page).limit(per_page).all()

    return jsonify(
        {
            "movies": [m.to_dict() for m in movies],
            "total": total,
            "page": page,
            "pages": pages,
        }
    )


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------
@app.route("/rate", methods=["POST"])
def rate_movie():
    data = request.get_json(force=True)
    user_id = data.get("user_id")
    movie_id = data.get("movie_id")
    score = data.get("score")

    if user_id is None or movie_id is None or score is None:
        return jsonify({"error": "user_id, movie_id, and score are required."}), 400

    try:
        score = float(score)
    except (TypeError, ValueError):
        return jsonify({"error": "score must be a number."}), 400

    if not (0.5 <= score <= 5.0):
        return jsonify({"error": "score must be between 0.5 and 5."}), 400

    # Upsert
    existing = Rating.query.filter_by(user_id=user_id, movie_id=movie_id).first()
    if existing:
        existing.score = score
    else:
        db.session.add(Rating(user_id=user_id, movie_id=movie_id, score=score))

    try:
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        return jsonify({"error": f"Database error: {exc}"}), 500

    return jsonify({"message": "Rating saved."})


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
@app.route("/recommend/<int:user_id>", methods=["GET"])
def recommend(user_id):
    all_movies = Movie.query.all()
    all_movie_ids = [m.id for m in all_movies]
    movie_map = {m.id: m for m in all_movies}

    rated = Rating.query.filter_by(user_id=user_id).all()
    rated_movie_ids = [r.movie_id for r in rated]

    results = get_recommendations(user_id, all_movie_ids, rated_movie_ids, top_n=10)

    # Fallback: new user or model not ready → top-10 by average rating
    if not results:
        from sqlalchemy import func

        top = (
            db.session.query(
                Rating.movie_id,
                func.avg(Rating.score).label("avg_score"),
            )
            .group_by(Rating.movie_id)
            .order_by(func.avg(Rating.score).desc())
            .limit(10)
            .all()
        )
        results = [(row.movie_id, row.avg_score / 5.0) for row in top]

        # If DB has no ratings at all, just return first 10 movies
        if not results:
            results = [(m.id, 0.5) for m in all_movies[:10]]

    recommendations = []
    for movie_id, pred_score in results:
        movie = movie_map.get(movie_id)
        if movie:
            recommendations.append(
                {
                    "id": movie.id,
                    "title": movie.title,
                    "genres": movie.genres,
                    "predicted_score": int(round(pred_score * 100)),
                }
            )

    return jsonify(recommendations)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@app.route("/history/<int:user_id>", methods=["GET"])
def history(user_id):
    ratings = (
        db.session.query(Rating, Movie)
        .join(Movie, Rating.movie_id == Movie.id)
        .filter(Rating.user_id == user_id)
        .order_by(Rating.id.desc())
        .all()
    )

    result = [
        {
            "movie_id": r.movie_id,
            "title": m.title,
            "genres": m.genres,
            "score": r.score,
        }
        for r, m in ratings
    ]

    return jsonify(result)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
@app.route("/stats/<int:user_id>", methods=["GET"])
def stats(user_id):
    ratings = (
        db.session.query(Rating, Movie)
        .join(Movie, Rating.movie_id == Movie.id)
        .filter(Rating.user_id == user_id)
        .all()
    )

    total_ratings = len(ratings)
    avg_rating = (
        round(sum(r.score for r, _ in ratings) / total_ratings, 2)
        if total_ratings
        else 0.0
    )

    # Count genres across all rated movies
    genre_counter: Counter = Counter()
    for _, movie in ratings:
        for g in _genre_list(movie.genres):
            genre_counter[g] += 1

    top_genre = genre_counter.most_common(1)[0][0] if genre_counter else "N/A"

    return jsonify(
        {
            "total_ratings": total_ratings,
            "avg_rating": avg_rating,
            "top_genre": top_genre,
            "model_ready": total_ratings >= 5 and is_model_ready(),
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
