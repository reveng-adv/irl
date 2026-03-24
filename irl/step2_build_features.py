"""
Step 2: Build Features for Supervised and IRL Models

For each evaluation sample (valid/test):
  - Compute user state features from their trajectory history
  - For each candidate (1 positive + 99 negatives):
    - Compute action features (movie genre, popularity)  
    - Compute pair features (genre match)
  - Assemble into feature matrices

Also builds training samples from trajectory timesteps.
"""

import numpy as np
import os
from typing import Dict, List, Tuple, Set
import config
from utils import save_pickle, load_pickle, cosine_sim


def compute_user_state(
    history_movie_ids: List[int],
    history_timestamps: List[int],
    current_timestamp: int,
    movie_genres: Dict[int, np.ndarray],
) -> np.ndarray:
    """
    Compute user state features from their history up to current time.
    
    Returns:
        np.ndarray of shape (NUM_GENRES + 2,):
        - [0:NUM_GENRES]: genre distribution (normalized counts)
        - [NUM_GENRES]:    log(activity count)
        - [NUM_GENRES+1]:  recency (normalized)
    """
    n_genres = config.NUM_GENRES
    
    if not history_movie_ids:
        # Cold start: zero features
        return np.zeros(n_genres + 2, dtype=np.float32)
    
    # Genre distribution: average of genre vectors in history
    genre_sum = np.zeros(n_genres, dtype=np.float32)
    for mid in history_movie_ids:
        if mid in movie_genres:
            genre_sum += movie_genres[mid]
    
    total = genre_sum.sum()
    if total > 0:
        genre_dist = genre_sum / total
    else:
        genre_dist = genre_sum
    
    # Activity: log of number of interactions
    activity = np.log1p(len(history_movie_ids))
    
    # Recency: time since last interaction (normalized to [0, 1] roughly)
    if history_timestamps:
        time_since_last = current_timestamp - max(history_timestamps)
        # Normalize: divide by 365 days in seconds, cap at 1
        recency = min(time_since_last / (365 * 24 * 3600), 1.0)
    else:
        recency = 1.0  # No history = maximally "stale"
    
    state = np.concatenate([genre_dist, [activity, recency]])
    return state.astype(np.float32)


def compute_action_features(
    movie_id: int,
    movie_genres: Dict[int, np.ndarray],
    movie_popularity: Dict[int, int],
) -> np.ndarray:
    """
    Compute action (candidate movie) features.
    
    Returns:
        np.ndarray of shape (NUM_GENRES + 1,):
        - [0:NUM_GENRES]: genre vector (multi-hot)
        - [NUM_GENRES]:    log(popularity)
    """
    n_genres = config.NUM_GENRES
    
    # Genre vector
    if movie_id in movie_genres:
        genre_vec = movie_genres[movie_id]
    else:
        genre_vec = np.zeros(n_genres, dtype=np.float32)
    
    # Popularity
    pop = movie_popularity.get(movie_id, 1)
    log_pop = np.log1p(pop)
    
    action = np.concatenate([genre_vec, [log_pop]])
    return action.astype(np.float32)


def compute_pair_feature(user_state: np.ndarray, action_features: np.ndarray) -> float:
    """
    Compute pairwise feature: cosine similarity between user genre distribution
    and candidate genre vector.
    """
    user_genre = user_state[:config.NUM_GENRES]
    cand_genre = action_features[:config.NUM_GENRES]
    return cosine_sim(user_genre, cand_genre)


def make_full_feature(user_state: np.ndarray, action_features: np.ndarray) -> np.ndarray:
    """
    Concatenate user state + action features + pair feature into one vector.
    
    Dimensions:
    - user_state:      NUM_GENRES + 2 = 22
    - action_features: NUM_GENRES + 1 = 21
    - pair_feature:    1
    Total = 44
    """
    pair = compute_pair_feature(user_state, action_features)
    return np.concatenate([user_state, action_features, [pair]]).astype(np.float32)


def sample_negatives(
    positive_movie: int,
    user_history_set: Set[int],
    candidate_pool: List[int],
    n_neg: int,
    rng: np.random.RandomState,
) -> List[int]:
    """
    Sample negative candidates: movies not in user's history and not the positive.
    Uses rejection sampling for speed on large candidate pools.
    """
    pool_size = len(candidate_pool)
    
    # Fast path: if history is small relative to pool, use rejection sampling
    if len(user_history_set) < pool_size * 0.3:
        negatives = []
        attempts = 0
        while len(negatives) < n_neg and attempts < n_neg * 10:
            idx = rng.randint(0, pool_size)
            m = candidate_pool[idx]
            if m != positive_movie and m not in user_history_set and m not in negatives:
                negatives.append(m)
            attempts += 1
        # Fallback if rejection sampling is too slow
        if len(negatives) < n_neg:
            eligible = [m for m in candidate_pool 
                        if m != positive_movie and m not in user_history_set]
            remaining = n_neg - len(negatives)
            extra = list(rng.choice(eligible, size=remaining, replace=True))
            negatives.extend(extra)
        return negatives[:n_neg]
    
    # Slow path: filter then sample
    eligible = [m for m in candidate_pool 
                if m != positive_movie and m not in user_history_set]
    
    if len(eligible) < n_neg:
        return list(rng.choice(eligible, size=n_neg, replace=True))
    else:
        return list(rng.choice(eligible, size=n_neg, replace=False))


def build_eval_samples(
    eval_df,
    trajectories: Dict,
    movie_genres: Dict,
    movie_popularity: Dict,
    candidate_pool: List[int],
    rng: np.random.RandomState,
    split_name: str = "eval",
) -> Dict:
    """
    Build feature matrices for validation or test evaluation.
    
    For each user:
      - State = features from their full trajectory
      - Candidates = 1 positive + 99 negatives  
      - Features = full feature vector for each candidate
    
    Returns dict with:
      - features: np.ndarray of shape (n_users, 100, FEATURE_DIM)
      - labels: np.ndarray of shape (n_users, 100) — 1 for positive, 0 for negative
      - positive_idx: np.ndarray of shape (n_users,) — index of positive in candidates
      - user_ids: list of user IDs
    """
    print(f"\n[2.{split_name}] Building {split_name} samples...")
    
    all_features = []
    all_labels = []
    all_positive_idx = []
    user_ids = []
    
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1  # 100 total
    
    for _, row in eval_df.iterrows():
        user_id = row['userId']
        target_movie = row['movieId']
        target_ts = row['timestamp']
        
        # Get user's trajectory (train history)
        traj = trajectories.get(user_id, [])
        history_movies = [m for m, t, r in traj]
        history_timestamps = [t for m, t, r in traj]
        history_set = set(history_movies)
        
        # Compute user state
        user_state = compute_user_state(
            history_movies, history_timestamps, target_ts, movie_genres
        )
        
        # Sample negatives
        negatives = sample_negatives(
            target_movie, history_set, candidate_pool,
            config.NUM_NEGATIVE_CANDIDATES, rng
        )
        
        # Build candidate list: positive at random position
        candidates = negatives.copy()
        pos_idx = rng.randint(0, n_candidates)
        candidates.insert(pos_idx, target_movie)
        
        # Compute features for each candidate
        sample_features = np.zeros((n_candidates, config.FEATURE_DIM), dtype=np.float32)
        sample_labels = np.zeros(n_candidates, dtype=np.float32)
        
        for i, mid in enumerate(candidates):
            action_feat = compute_action_features(mid, movie_genres, movie_popularity)
            sample_features[i] = make_full_feature(user_state, action_feat)
        
        sample_labels[pos_idx] = 1.0
        
        all_features.append(sample_features)
        all_labels.append(sample_labels)
        all_positive_idx.append(pos_idx)
        user_ids.append(user_id)
    
    result = {
        'features': np.array(all_features),       # (n_users, 100, 44)
        'labels': np.array(all_labels),             # (n_users, 100)
        'positive_idx': np.array(all_positive_idx), # (n_users,)
        'user_ids': user_ids,
    }
    
    print(f"  {split_name} samples: {result['features'].shape[0]} users, "
          f"{result['features'].shape[1]} candidates each, "
          f"{result['features'].shape[2]} features")
    
    return result


def build_train_samples(
    trajectories: Dict,
    movie_genres: Dict,
    movie_popularity: Dict,
    candidate_pool: List[int],
    rng: np.random.RandomState,
) -> Dict:
    """
    Build training samples from trajectory timesteps.
    
    For each user, for each timestep t >= 1 in their trajectory:
      - State = features from history up to t-1
      - Positive action = movie at timestep t
      - Negative actions = sampled movies
      
    Returns dict with:
      - features: np.ndarray of shape (n_samples, 100, FEATURE_DIM)
      - labels: np.ndarray of shape (n_samples, 100)
      - positive_idx: np.ndarray of shape (n_samples,)
    """
    print(f"\n[2.train] Building training samples from trajectories...")
    
    all_features = []
    all_labels = []
    all_positive_idx = []
    
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1
    
    total_users = len(trajectories)
    processed_users = 0
    
    for user_id, traj in trajectories.items():
        if len(traj) < 2:
            continue
        
        processed_users += 1
        if processed_users % 500 == 0:
            print(f"    Processing user {processed_users}/{total_users} "
                  f"({len(all_features)} samples so far)...")
        
        # For each timestep starting from t=1 (need at least 1 history item)
        for t in range(1, len(traj)):
            # History up to t-1
            history_movies = [m for m, ts, r in traj[:t]]
            history_timestamps = [ts for m, ts, r in traj[:t]]
            history_set = set(history_movies)
            current_ts = traj[t][1]
            
            # Current action (expert choice)
            target_movie = traj[t][0]
            
            # Compute state
            user_state = compute_user_state(
                history_movies, history_timestamps, current_ts, movie_genres
            )
            
            # Sample negatives
            negatives = sample_negatives(
                target_movie, history_set, candidate_pool,
                config.NUM_NEGATIVE_CANDIDATES, rng
            )
            
            # Build candidate list
            candidates = negatives.copy()
            pos_idx = rng.randint(0, n_candidates)
            candidates.insert(pos_idx, target_movie)
            
            # Compute features
            sample_features = np.zeros((n_candidates, config.FEATURE_DIM), dtype=np.float32)
            sample_labels = np.zeros(n_candidates, dtype=np.float32)
            
            for i, mid in enumerate(candidates):
                action_feat = compute_action_features(mid, movie_genres, movie_popularity)
                sample_features[i] = make_full_feature(user_state, action_feat)
            
            sample_labels[pos_idx] = 1.0
            
            all_features.append(sample_features)
            all_labels.append(sample_labels)
            all_positive_idx.append(pos_idx)
    
    result = {
        'features': np.array(all_features),
        'labels': np.array(all_labels),
        'positive_idx': np.array(all_positive_idx),
    }
    
    print(f"  Training samples: {result['features'].shape[0]} timesteps, "
          f"{result['features'].shape[1]} candidates each, "
          f"{result['features'].shape[2]} features")
    
    return result


def main():
    print("=" * 60)
    print("  Step 2: Build Features")
    print("=" * 60)
    
    # Load step 1 outputs
    print("\n[2.0] Loading step 1 outputs...")
    train_df = load_pickle(os.path.join(config.OUTPUT_DIR, "train_df.pkl"))
    valid_df = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_df.pkl"))
    test_df = load_pickle(os.path.join(config.OUTPUT_DIR, "test_df.pkl"))
    trajectories = load_pickle(os.path.join(config.OUTPUT_DIR, "trajectories.pkl"))
    movie_popularity = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_popularity.pkl"))
    movie_genres = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_genres.pkl"))
    candidate_pool = load_pickle(os.path.join(config.OUTPUT_DIR, "candidate_pool.pkl"))
    
    rng = np.random.RandomState(config.RANDOM_SEED)
    
    # Build training samples (from trajectory timesteps)
    train_samples = build_train_samples(
        trajectories, movie_genres, movie_popularity, candidate_pool, rng
    )
    
    # Build validation samples
    valid_samples = build_eval_samples(
        valid_df, trajectories, movie_genres, movie_popularity, candidate_pool, rng,
        split_name="valid"
    )
    
    # Build test samples
    test_samples = build_eval_samples(
        test_df, trajectories, movie_genres, movie_popularity, candidate_pool, rng,
        split_name="test"
    )
    
    # Save
    print("\n[2.save] Saving feature matrices...")
    save_pickle(train_samples, os.path.join(config.OUTPUT_DIR, "train_samples.pkl"))
    save_pickle(valid_samples, os.path.join(config.OUTPUT_DIR, "valid_samples.pkl"))
    save_pickle(test_samples, os.path.join(config.OUTPUT_DIR, "test_samples.pkl"))
    
    print("\n" + "=" * 60)
    print("  Step 2 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
