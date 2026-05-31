"""
seed_movies.py
--------------
Populates the CineMatch SQLite database with movies from the MovieLens 100K
dataset (u.item file).

This script is idempotent — it checks for existing records before inserting,
so it is safe to run multiple times.

Usage:
    python data/seed_movies.py

Prerequisites:
    - backend/cinematch.db will be created if it does not exist.
    - data/u.item must be present (MovieLens 100K dataset).
"""

import os
import sys

# ---------------------------------------------------------------------------
# Make sure the backend package is importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.join(_SCRIPT_DIR, "..", "backend")
sys.path.insert(0, _BACKEND_DIR)

from flask import Flask  # noqa: E402
from models import Movie, db  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DATA_DIR = _SCRIPT_DIR
_ITEM_FILE = os.path.join(_DATA_DIR, "u.item")
_DB_PATH = os.path.join(_BACKEND_DIR, "cinematch.db")

# ---------------------------------------------------------------------------
# Genre names in the order they appear as flags in u.item (columns 6–24)
# ---------------------------------------------------------------------------
GENRE_NAMES = [
    "Unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


# ---------------------------------------------------------------------------
# Parse u.item
# ---------------------------------------------------------------------------
def parse_movies(path: str) -> list:
    """Return a list of dicts with 'id', 'title', 'genres'."""
    movies = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 24:
                continue  # malformed line

            movie_id = int(parts[0])
            title = parts[1].strip()

            # Genre flags start at index 6 (after movieId|title|release_date|
            # video_release_date|imdb_url)
            genre_flags = parts[5:]  # index 5 onward are the 19 genre flags
            genres = [
                GENRE_NAMES[i]
                for i, flag in enumerate(genre_flags[:19])
                if flag.strip() == "1"
            ]
            genres_str = ", ".join(genres) if genres else "Unknown"

            movies.append({"id": movie_id, "title": title, "genres": genres_str})

    return movies


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def seed():
    if not os.path.exists(_ITEM_FILE):
        print(
            f"ERROR: {_ITEM_FILE} not found.\n"
            "Please download the MovieLens 100K dataset and place u.item "
            "in the data/ directory."
        )
        sys.exit(1)

    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{_DB_PATH}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    db.init_app(app)

    with app.app_context():
        db.create_all()

        movies = parse_movies(_ITEM_FILE)
        print(f"[seed] Parsed {len(movies)} movies from u.item.")

        inserted = 0
        updated = 0
        for m in movies:
            existing = Movie.query.get(m["id"])
            if existing is None:
                db.session.add(Movie(id=m["id"], title=m["title"], genres=m["genres"]))
                inserted += 1
            else:
                # Update title/genres in case the file changed
                if existing.title != m["title"] or existing.genres != m["genres"]:
                    existing.title = m["title"]
                    existing.genres = m["genres"]
                    updated += 1

        db.session.commit()
        print(
            f"[seed] Done. Inserted: {inserted}, Updated: {updated}, "
            f"Skipped: {len(movies) - inserted - updated}."
        )


if __name__ == "__main__":
    seed()
