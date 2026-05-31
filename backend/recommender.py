"""
recommender.py
--------------
Loads the trained NCF model and encoders at import time and exposes
get_recommendations() for use in app.py.
"""

import os
import pickle
import numpy as np

# ---------------------------------------------------------------------------
# Paths (relative to this file's location)
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_BASE_DIR, "..", "model", "ncf_model.keras")
_ENC_PATH = os.path.join(_BASE_DIR, "..", "model", "encoders.pkl")

# ---------------------------------------------------------------------------
# Load model + encoders once at import time
# ---------------------------------------------------------------------------
_model = None
_user_enc = None
_movie_enc = None
_model_loaded = False

try:
    import tensorflow as tf  # noqa: F401 — imported for side-effects (GPU init)
    from tensorflow import keras

    if os.path.exists(_MODEL_PATH) and os.path.exists(_ENC_PATH):
        _model = keras.models.load_model(_MODEL_PATH)
        with open(_ENC_PATH, "rb") as f:
            _encoders = pickle.load(f)
        _user_enc = _encoders["user_enc"]
        _movie_enc = _encoders["movie_enc"]
        _model_loaded = True
        print("[recommender] NCF model and encoders loaded successfully.")
    else:
        print(
            "[recommender] WARNING: model files not found. "
            "Run model/train_model.py first."
        )
except Exception as exc:  # pragma: no cover
    print(f"[recommender] WARNING: could not load model — {exc}")


def is_model_ready() -> bool:
    """Return True if the model was loaded successfully."""
    return _model_loaded


def get_recommendations(
    user_id: int,
    all_movie_ids: list,
    rated_movie_ids: list,
    top_n: int = 10,
) -> list:
    """
    Return up to *top_n* movie IDs sorted by predicted score (descending).

    Parameters
    ----------
    user_id        : internal DB user id (integer)
    all_movie_ids  : list of all movie ids in the DB
    rated_movie_ids: list of movie ids already rated by this user
    top_n          : number of recommendations to return

    Returns
    -------
    List of (movie_id, predicted_score) tuples, or [] if the model is not
    ready or the user is unknown to the encoder.
    """
    if not _model_loaded:
        return []

    # Check whether this user was seen during training
    try:
        _user_enc.transform([user_id])
    except ValueError:
        # User not in encoder — new user, caller handles fallback
        return []

    # Filter out already-rated movies
    rated_set = set(rated_movie_ids)
    unseen_ids = [mid for mid in all_movie_ids if mid not in rated_set]

    if not unseen_ids:
        return []

    # Filter to movies the encoder knows about
    known_movie_ids = set(_movie_enc.classes_)
    unseen_ids = [mid for mid in unseen_ids if mid in known_movie_ids]

    if not unseen_ids:
        return []

    # Encode
    try:
        enc_user = _user_enc.transform([user_id] * len(unseen_ids))
        enc_movies = _movie_enc.transform(unseen_ids)
    except ValueError:
        return []

    enc_user = np.array(enc_user)
    enc_movies = np.array(enc_movies)

    # Predict in one batch
    predictions = _model.predict(
        [enc_user, enc_movies], batch_size=512, verbose=0
    ).flatten()

    # Sort descending and take top_n
    top_indices = np.argsort(predictions)[::-1][:top_n]
    results = [(unseen_ids[i], float(predictions[i])) for i in top_indices]

    return results
