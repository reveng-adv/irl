"""
Step 0: Explore MovieLens Data

Loads raw data, reports statistics, checks data quality.
This is a diagnostic step — no outputs are saved for downstream use.
"""

import pandas as pd
import numpy as np
import config
from utils import load_ratings, load_movies, load_tags


def main():
    print("=" * 60)
    print("  Step 0: MovieLens Data Exploration")
    print("=" * 60)

    # ──────────────────────────────────────────
    # Load raw data
    # ──────────────────────────────────────────
    print("\n[1] Loading raw data...")
    ratings = load_ratings(config.RATINGS_FILE, config.DATA_FORMAT)
    movies = load_movies(config.MOVIES_FILE, config.DATA_FORMAT)
    tags = load_tags(config.TAGS_FILE, config.DATA_FORMAT)

    print(f"  ratings: {len(ratings):,} rows")
    print(f"  movies:  {len(movies):,} rows")
    print(f"  tags:    {len(tags):,} rows")

    # ──────────────────────────────────────────
    # Basic statistics
    # ──────────────────────────────────────────
    print("\n[2] Basic statistics...")
    n_users = ratings['userId'].nunique()
    n_movies = ratings['movieId'].nunique()
    n_ratings = len(ratings)
    sparsity = 1 - n_ratings / (n_users * n_movies)

    print(f"  Users:       {n_users:,}")
    print(f"  Movies:      {n_movies:,}")
    print(f"  Ratings:     {n_ratings:,}")
    print(f"  Sparsity:    {sparsity:.4f} ({sparsity*100:.2f}%)")

    # ──────────────────────────────────────────
    # Rating distribution
    # ──────────────────────────────────────────
    print("\n[3] Rating distribution...")
    rating_counts = ratings['rating'].value_counts().sort_index()
    for rating, count in rating_counts.items():
        pct = count / n_ratings * 100
        bar = "#" * int(pct)
        print(f"  {rating:4.1f}: {count:6,} ({pct:5.1f}%) {bar}")

    # ──────────────────────────────────────────
    # Positive interactions (rating >= threshold)
    # ──────────────────────────────────────────
    print(f"\n[4] Positive interactions (rating >= {config.POSITIVE_THRESHOLD})...")
    positive_mask = ratings['rating'] >= config.POSITIVE_THRESHOLD
    n_positive = positive_mask.sum()
    print(f"  Positive ratings: {n_positive:,} ({n_positive/n_ratings*100:.1f}%)")

    # ──────────────────────────────────────────
    # Ratings per user distribution
    # ──────────────────────────────────────────
    print("\n[5] Ratings per user distribution...")
    ratings_per_user = ratings.groupby('userId').size()
    print(f"  Min:    {ratings_per_user.min()}")
    print(f"  25th:   {ratings_per_user.quantile(0.25):.0f}")
    print(f"  Median: {ratings_per_user.median():.0f}")
    print(f"  75th:   {ratings_per_user.quantile(0.75):.0f}")
    print(f"  Max:    {ratings_per_user.max()}")
    print(f"  Mean:   {ratings_per_user.mean():.1f}")

    # ──────────────────────────────────────────
    # Ratings per movie distribution
    # ──────────────────────────────────────────
    print("\n[6] Ratings per movie distribution...")
    ratings_per_movie = ratings.groupby('movieId').size()
    print(f"  Min:    {ratings_per_movie.min()}")
    print(f"  25th:   {ratings_per_movie.quantile(0.25):.0f}")
    print(f"  Median: {ratings_per_movie.median():.0f}")
    print(f"  75th:   {ratings_per_movie.quantile(0.75):.0f}")
    print(f"  Max:    {ratings_per_movie.max()}")
    print(f"  Mean:   {ratings_per_movie.mean():.1f}")

    # ──────────────────────────────────────────
    # After filtering
    # ──────────────────────────────────────────
    print(f"\n[7] After filtering (users >= {config.MIN_USER_RATINGS} ratings, "
          f"movies >= {config.MIN_MOVIE_RATINGS} ratings)...")

    # Filter users
    valid_users = ratings_per_user[ratings_per_user >= config.MIN_USER_RATINGS].index
    # Filter movies
    valid_movies = ratings_per_movie[ratings_per_movie >= config.MIN_MOVIE_RATINGS].index

    filtered = ratings[
        ratings['userId'].isin(valid_users) &
        ratings['movieId'].isin(valid_movies)
    ]

    n_users_f = filtered['userId'].nunique()
    n_movies_f = filtered['movieId'].nunique()
    n_ratings_f = len(filtered)

    print(f"  Users:   {n_users_f:,} (was {n_users:,})")
    print(f"  Movies:  {n_movies_f:,} (was {n_movies:,})")
    print(f"  Ratings: {n_ratings_f:,} (was {n_ratings:,})")

    # Positive interactions after filtering
    n_positive_f = (filtered['rating'] >= config.POSITIVE_THRESHOLD).sum()
    print(f"  Positive ratings: {n_positive_f:,}")

    # Users with enough positives for train/valid/test
    positive_per_user = filtered[filtered['rating'] >= config.POSITIVE_THRESHOLD].groupby('userId').size()
    eligible_users = positive_per_user[positive_per_user >= config.MIN_POSITIVE_PER_USER]
    print(f"  Users with >= {config.MIN_POSITIVE_PER_USER} positives: {len(eligible_users):,}")

    # ──────────────────────────────────────────
    # Genre coverage
    # ──────────────────────────────────────────
    print("\n[8] Genre distribution in movies...")
    all_genres_found = set()
    genre_counts = {}
    for genres_str in movies['genres']:
        for g in genres_str.split('|'):
            g = g.strip()
            all_genres_found.add(g)
            genre_counts[g] = genre_counts.get(g, 0) + 1

    for genre in sorted(genre_counts, key=genre_counts.get, reverse=True):
        print(f"  {genre:25s}: {genre_counts[genre]:,}")

    # Check if our genre list covers all
    missing = all_genres_found - set(config.ALL_GENRES)
    if missing:
        print(f"\n  WARNING: Genres in data not in config: {missing}")
    extra = set(config.ALL_GENRES) - all_genres_found
    if extra:
        print(f"  INFO: Genres in config not in data: {extra}")

    # ──────────────────────────────────────────
    # Timestamp range
    # ──────────────────────────────────────────
    print("\n[9] Timestamp range...")
    ts_min = pd.to_datetime(ratings['timestamp'], unit='s')
    print(f"  Earliest: {ts_min.min()}")
    print(f"  Latest:   {ts_min.max()}")
    print(f"  Span:     {(ts_min.max() - ts_min.min()).days} days")

    # ──────────────────────────────────────────
    # Tags overview
    # ──────────────────────────────────────────
    print("\n[10] Tags overview...")
    n_tag_users = tags['userId'].nunique()
    n_tag_movies = tags['movieId'].nunique()
    n_unique_tags = tags['tag'].nunique()
    print(f"  Total tag applications: {len(tags):,}")
    print(f"  Unique tags:           {n_unique_tags:,}")
    print(f"  Users who tagged:      {n_tag_users:,}")
    print(f"  Movies tagged:         {n_tag_movies:,}")

    print("\n  Top 15 tags:")
    top_tags = tags['tag'].str.lower().value_counts().head(15)
    for tag, count in top_tags.items():
        print(f"    {tag:30s}: {count:,}")

    print("\n" + "=" * 60)
    print("  Step 0 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
