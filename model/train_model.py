"""
train_model.py
--------------
Trains a Neural Collaborative Filtering (NCF) model on the MovieLens 100K
dataset and saves:
  - model/ncf_model.h5   (trained Keras model)
  - model/encoders.pkl   (dict with 'user_enc' and 'movie_enc' LabelEncoders)

Usage:
    python model/train_model.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_SCRIPT_DIR, "..", "data")
_RATINGS_FILE = os.path.join(_DATA_DIR, "u.data")
_MODEL_OUT = os.path.join(_SCRIPT_DIR, "ncf_model.keras")
_ENC_OUT = os.path.join(_SCRIPT_DIR, "encoders.pkl")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_ratings(path: str) -> pd.DataFrame:
    print(f"[train] Loading ratings from {path} …")
    df = pd.read_csv(
        path,
        sep="\t",
        names=["userId", "movieId", "rating", "timestamp"],
        engine="python",
    )
    print(f"[train] Loaded {len(df):,} ratings.")
    return df


# ---------------------------------------------------------------------------
# Preprocess
# ---------------------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    user_enc = LabelEncoder()
    movie_enc = LabelEncoder()

    df = df.copy()
    df["user_idx"] = user_enc.fit_transform(df["userId"])
    df["movie_idx"] = movie_enc.fit_transform(df["movieId"])
    df["rating_norm"] = df["rating"] / 5.0  # normalise to [0, 1]

    n_users = df["user_idx"].nunique()
    n_movies = df["movie_idx"].nunique()
    print(f"[train] {n_users} unique users, {n_movies} unique movies.")

    return df, user_enc, movie_enc, n_users, n_movies


# ---------------------------------------------------------------------------
# Build NCF model
# ---------------------------------------------------------------------------
def build_model(n_users: int, n_movies: int, embed_size: int = 50) -> keras.Model:
    user_input = layers.Input(shape=(1,), name="user_input")
    movie_input = layers.Input(shape=(1,), name="movie_input")

    user_embed = layers.Embedding(n_users, embed_size, name="user_embedding")(
        user_input
    )
    movie_embed = layers.Embedding(n_movies, embed_size, name="movie_embedding")(
        movie_input
    )

    user_vec = layers.Flatten(name="user_flatten")(user_embed)
    movie_vec = layers.Flatten(name="movie_flatten")(movie_embed)

    concat = layers.Concatenate(name="concat")([user_vec, movie_vec])

    x = layers.Dense(128, activation="relu", name="dense_1")(concat)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    x = layers.Dense(32, activation="relu", name="dense_3")(x)
    output = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=[user_input, movie_input], outputs=output)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.summary()
    return model


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train():
    if not os.path.exists(_RATINGS_FILE):
        raise FileNotFoundError(
            f"Ratings file not found: {_RATINGS_FILE}\n"
            "Please download the MovieLens 100K dataset and place u.data "
            "in the data/ directory."
        )

    df = load_ratings(_RATINGS_FILE)
    df, user_enc, movie_enc, n_users, n_movies = preprocess(df)

    model = build_model(n_users, n_movies)

    X_user = df["user_idx"].values
    X_movie = df["movie_idx"].values
    y = df["rating_norm"].values

    print("[train] Starting training …")
    model.fit(
        [X_user, X_movie],
        y,
        epochs=10,
        batch_size=256,
        validation_split=0.2,
        verbose=1,
    )

    # Save model in native Keras format (avoids HDF5 metric serialization issues)
    model.save(_MODEL_OUT)
    print(f"[train] Model saved to {_MODEL_OUT}")

    # Save encoders
    with open(_ENC_OUT, "wb") as f:
        pickle.dump({"user_enc": user_enc, "movie_enc": movie_enc}, f)
    print(f"[train] Encoders saved to {_ENC_OUT}")

    print("[train] Done.")


if __name__ == "__main__":
    train()
