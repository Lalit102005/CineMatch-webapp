from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import UniqueConstraint

db = SQLAlchemy()


class User(db.Model):
    __tablename__ = "user"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    ratings = db.relationship("Rating", backref="user", lazy=True)

    def to_dict(self):
        return {"id": self.id, "username": self.username}


class Movie(db.Model):
    __tablename__ = "movie"

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    genres = db.Column(db.String(200))
    ratings = db.relationship("Rating", backref="movie", lazy=True)

    def to_dict(self):
        return {"id": self.id, "title": self.title, "genres": self.genres}


class Rating(db.Model):
    __tablename__ = "rating"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    movie_id = db.Column(db.Integer, db.ForeignKey("movie.id"), nullable=False)
    score = db.Column(db.Float, nullable=False)

    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_user_movie"),)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "movie_id": self.movie_id,
            "score": self.score,
        }
