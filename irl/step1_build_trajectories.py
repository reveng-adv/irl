"""
Step 1: Build Trajectories from MovieLens Data

Pipeline:
1. Load and filter ratings + movies
2. Keep only positive interactions (rating >= 4.0)
3. Sort each user's positives by timestamp
4. Time-based split: last -> test, second-to-last -> valid, rest -> train
5. Save processed data
"""

import pandas as pd
import numpy as np
import os
import config
from utils import save_pickle, genre_string_to_vector, load_ratings, load_movies


def load_and_filter():
    """Load raw data and apply user/movie filtering."""
    print("\n[1.1] Loading raw data...")
    ratings = load_ratings(config.RATINGS_FILE, config.DATA_FORMAT)
    movies = load_movies(config.MOVIES_FILE, config.DATA_FORMAT)

    print(f"  Raw: {len(ratings):,} ratings, {ratings['userId'].nunique()} users, "
          f"{ratings['movieId'].nunique()} movies")

    # Filter by minimum ratings
    user_counts = ratings.groupby('userId').size()
    valid_users = user_counts[user_counts >= config.MIN_USER_RATINGS].index

    movie_counts = ratings.groupby('movieId').size()
    valid_movies = movie_counts[movie_counts >= config.MIN_MOVIE_RATINGS].index

    ratings = ratings[
        ratings['userId'].isin(valid_users) &
        ratings['movieId'].isin(valid_movies)
    ].copy()

    print(f"  After user/movie filter: {len(ratings):,} ratings, "
          f"{ratings['userId'].nunique()} users, {ratings['movieId'].nunique()} movies")

    return ratings, movies


def extract_positives(ratings):
    """Keep only positive interactions (rating >= threshold)."""
    print(f"\n[1.2] Extracting positives (rating >= {config.POSITIVE_THRESHOLD})...")
    positives = ratings[ratings['rating'] >= config.POSITIVE_THRESHOLD].copy()
    positives = positives.sort_values(['userId', 'timestamp']).reset_index(drop=True)
    print(f"  Positive interactions: {len(positives):,}")
    print(f"  Users with positives: {positives['userId'].nunique()}")
    return positives


def time_split(positives):
    """
    Time-based split per user:
    - Last positive -> test
    - Second-to-last -> valid
    - Rest -> train
    
    Users with < MIN_POSITIVE_PER_USER positives are dropped.
    """
    print(f"\n[1.3] Time-based train/valid/test split...")

    train_rows = []
    valid_rows = []
    test_rows = []
    dropped_users = 0

    for user_id, group in positives.groupby('userId'):
        group = group.sort_values('timestamp')
        n = len(group)

        if n < config.MIN_POSITIVE_PER_USER:
            dropped_users += 1
            continue

        # Last -> test, second-to-last -> valid, rest -> train
        test_rows.append(group.iloc[-1])
        valid_rows.append(group.iloc[-2])
        if n > 2:
            train_rows.extend(group.iloc[:-2].to_dict('records'))

    train_df = pd.DataFrame(train_rows)
    valid_df = pd.DataFrame(valid_rows)
    test_df = pd.DataFrame(test_rows)

    print(f"  Dropped {dropped_users} users with < {config.MIN_POSITIVE_PER_USER} positives")
    print(f"  Train: {len(train_df):,} interactions")
    print(f"  Valid: {len(valid_df):,} samples (1 per user)")
    print(f"  Test:  {len(test_df):,} samples (1 per user)")
    print(f"  Users: {len(valid_df):,}")

    return train_df, valid_df, test_df


def build_user_trajectories(train_df):
    """
    Build chronological trajectory per user from train data.
    
    Returns:
        Dict[user_id -> list of (movieId, timestamp, rating)] sorted by time.
    """
    print(f"\n[1.4] Building user trajectories from train data...")
    trajectories = {}

    for user_id, group in train_df.groupby('userId'):
        group = group.sort_values('timestamp')
        traj = list(zip(
            group['movieId'].tolist(),
            group['timestamp'].tolist(),
            group['rating'].tolist()
        ))
        # Cap trajectory length to limit memory for large datasets
        if config.MAX_TRAIN_STEPS_PER_USER and len(traj) > config.MAX_TRAIN_STEPS_PER_USER:
            traj = traj[-config.MAX_TRAIN_STEPS_PER_USER:]  # Keep most recent
        trajectories[user_id] = traj

    traj_lengths = [len(t) for t in trajectories.values()]
    print(f"  Users with trajectories: {len(trajectories):,}")
    print(f"  Trajectory length — min: {min(traj_lengths)}, "
          f"median: {np.median(traj_lengths):.0f}, "
          f"max: {max(traj_lengths)}, "
          f"mean: {np.mean(traj_lengths):.1f}")

    return trajectories


def compute_movie_popularity(train_df, all_ratings):
    """
    Compute movie popularity (total rating count in full filtered data).
    Using all_ratings (not just positives) for popularity.
    """
    print(f"\n[1.5] Computing movie popularity...")
    popularity = all_ratings.groupby('movieId').size().to_dict()
    print(f"  Movies with popularity data: {len(popularity):,}")
    return popularity


def build_movie_genre_map(movies):
    """Build mapping from movieId to genre vector."""
    print(f"\n[1.6] Building movie genre map...")
    movie_genres = {}
    for _, row in movies.iterrows():
        mid = row['movieId']
        genre_vec = genre_string_to_vector(
            row['genres'], config.GENRE_TO_IDX, config.NUM_GENRES
        )
        movie_genres[mid] = genre_vec

    print(f"  Movies with genre data: {len(movie_genres):,}")
    return movie_genres


def build_candidate_pool(train_df, valid_df, test_df):
    """
    Get the set of all eligible movies for negative sampling.
    Only movies that appear in the filtered ratings.
    """
    all_movies = set(train_df['movieId'].unique())
    # Also include movies from valid/test targets (they are valid movies)
    all_movies.update(valid_df['movieId'].unique())
    all_movies.update(test_df['movieId'].unique())
    print(f"\n[1.7] Candidate pool: {len(all_movies):,} movies")
    return sorted(all_movies)


def main():
    print("=" * 60)
    print("  Step 1: Build Trajectories")
    print("=" * 60)

    # Load and filter
    ratings, movies = load_and_filter()

    # Extract positives
    positives = extract_positives(ratings)

    # Time-based split
    train_df, valid_df, test_df = time_split(positives)

    # Build trajectories from train
    trajectories = build_user_trajectories(train_df)

    # Movie metadata
    movie_popularity = compute_movie_popularity(train_df, ratings)
    movie_genres = build_movie_genre_map(movies)

    # Candidate pool
    candidate_pool = build_candidate_pool(train_df, valid_df, test_df)

    # ──────────────────────────────────────────
    # Save everything
    # ──────────────────────────────────────────
    print("\n[1.8] Saving outputs...")
    save_pickle(train_df, os.path.join(config.OUTPUT_DIR, "train_df.pkl"))
    save_pickle(valid_df, os.path.join(config.OUTPUT_DIR, "valid_df.pkl"))
    save_pickle(test_df, os.path.join(config.OUTPUT_DIR, "test_df.pkl"))
    save_pickle(trajectories, os.path.join(config.OUTPUT_DIR, "trajectories.pkl"))
    save_pickle(movie_popularity, os.path.join(config.OUTPUT_DIR, "movie_popularity.pkl"))
    save_pickle(movie_genres, os.path.join(config.OUTPUT_DIR, "movie_genres.pkl"))
    save_pickle(candidate_pool, os.path.join(config.OUTPUT_DIR, "candidate_pool.pkl"))

    print("\n" + "=" * 60)
    print("  Step 1 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
