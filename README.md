# 🎬 CineMatch — AI Movie Recommender System

CineMatch is a full-stack web application that delivers personalised movie recommendations using a **Neural Collaborative Filtering (NCF)** model trained on the MovieLens 100K dataset.

---

## Tech Stack

| Layer     | Technology                              |
|-----------|-----------------------------------------|
| Backend   | Python 3.10+, Flask, Flask-SQLAlchemy   |
| Database  | SQLite                                  |
| ML Model  | TensorFlow / Keras (NCF)                |
| Frontend  | HTML5, CSS3, Vanilla JavaScript         |
| Auth      | Werkzeug password hashing               |

---

## Setup Instructions

### 1. Install Python dependencies

```bash
pip install -r backend/requirements.txt
```

### 2. Download the MovieLens 100K dataset

Go to https://grouplens.org/datasets/movielens/100k/ and download `ml-100k.zip`.

Extract and copy these two files into the `data/` directory:

```
data/u.data    ← ratings (userId, movieId, rating, timestamp)
data/u.item    ← movie metadata (movieId, title, genres…)
```

### 3. Seed the database

Parses `u.item` and populates the `Movie` table in `backend/cinematch.db`.  
This script is **idempotent** — safe to run multiple times.

```bash
python data/seed_movies.py
```

### 4. Train the NCF model

Reads `u.data`, trains the model for 10 epochs, and saves:
- `model/ncf_model.keras` — trained Keras model
- `model/encoders.pkl` — LabelEncoders for users and movies

```bash
python model/train_model.py
```

Training takes ~2–5 minutes on CPU.

### 5. Start the backend server

```bash
python backend/app.py
```

The API will be available at `http://localhost:5000`.

### 6. Open the frontend

Open `frontend/index.html` directly in your browser (no web server needed).

```
frontend/index.html   ← Login / Register
frontend/home.html    ← Browse & rate movies
frontend/recommendations.html  ← Personalised picks
```

---

## API Endpoint Reference

| Method | Endpoint              | Description                                      |
|--------|-----------------------|--------------------------------------------------|
| POST   | `/register`           | Create a new account `{ username, password }`    |
| POST   | `/login`              | Authenticate `{ username, password }`            |
| GET    | `/movies`             | Paginated movie list `?page=&genre=&search=`     |
| POST   | `/rate`               | Rate a movie `{ user_id, movie_id, score }`      |
| GET    | `/recommend/<user_id>`| Top-10 personalised recommendations              |
| GET    | `/history/<user_id>`  | All ratings by a user with movie details         |
| GET    | `/stats/<user_id>`    | Rating count, avg score, top genre, model status |

---

## Folder Structure

```
movie-recommender/
├── model/
│   ├── train_model.py        ← NCF training script
│   ├── ncf_model.keras       ← generated after training
│   └── encoders.pkl          ← generated after training
├── backend/
│   ├── app.py                ← Flask application
│   ├── models.py             ← SQLAlchemy ORM models
│   ├── recommender.py        ← Model inference module
│   └── requirements.txt
├── data/
│   ├── seed_movies.py        ← DB seeding script
│   ├── u.data                ← (you provide) MovieLens ratings
│   └── u.item                ← (you provide) MovieLens movie info
├── frontend/
│   ├── index.html            ← Login / Register
│   ├── home.html             ← Browse & rate movies
│   ├── recommendations.html  ← Personalised results
│   └── style.css             ← Shared styles
└── README.md
```

---

## How the NCF Model Works

Neural Collaborative Filtering replaces the dot-product of traditional matrix factorisation with a multi-layer neural network. Each user and movie is mapped to a dense embedding vector (size 50); these vectors are concatenated and passed through three fully-connected layers (128 → 64 → 32 units with ReLU activations and dropout), producing a predicted rating score in [0, 1] via a sigmoid output. The model learns non-linear user–item interaction patterns that classic collaborative filtering cannot capture, resulting in more nuanced and accurate personalised recommendations.

---

## Notes

- Recommendations fall back to **top-rated movies by average score** for new users (fewer than 5 ratings or not seen during training).
- CORS is enabled for all routes so the frontend works when opened as a local `file://` URL.
- The SQLite database (`backend/cinematch.db`) is created automatically on first run.
