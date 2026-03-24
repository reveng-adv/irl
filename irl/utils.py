"""
Shared utility functions for IRL + PersonaAgent pipeline.
Metrics, I/O helpers, and common operations.
"""

import numpy as np
import json
import os
import pickle
import pandas as pd
from typing import Dict, List, Any


# ──────────────────────────────────────────────
# Dataset-Aware Data Loading
# ──────────────────────────────────────────────

def load_ratings(ratings_file: str, data_format: str = "csv") -> pd.DataFrame:
    """Load ratings file, handling both CSV and DAT formats."""
    if data_format == "dat":
        # ml-1m: UserID::MovieID::Rating::Timestamp (no header)
        df = pd.read_csv(ratings_file, sep="::", header=None, engine="python",
                         names=["userId", "movieId", "rating", "timestamp"],
                         encoding="latin-1")
    else:
        df = pd.read_csv(ratings_file)
    return df


def load_movies(movies_file: str, data_format: str = "csv") -> pd.DataFrame:
    """Load movies file, handling both CSV and DAT formats. Normalizes genre names."""
    if data_format == "dat":
        # ml-1m: MovieID::Title::Genres (no header)
        df = pd.read_csv(movies_file, sep="::", header=None, engine="python",
                         names=["movieId", "title", "genres"],
                         encoding="latin-1")
    else:
        df = pd.read_csv(movies_file)
    
    # Normalize genre names: "Children's" -> "Children"
    df['genres'] = df['genres'].str.replace("Children's", "Children", regex=False)
    return df


def load_tags(tags_file, data_format: str = "csv") -> pd.DataFrame:
    """Load tags file. Returns empty DataFrame if file is None (ml-1m has no tags)."""
    if tags_file is None:
        return pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    return pd.read_csv(tags_file)


# ──────────────────────────────────────────────
# Evaluation Metrics
# ──────────────────────────────────────────────

def hit_rate_at_k(rankings: List[int], k: int) -> float:
    """
    Compute Hit Rate @ K.
    
    Args:
        rankings: List of ranks of the true positive item (1-indexed).
                  e.g., [1, 5, 23, 2] means in the first sample the true item was ranked 1st.
        k: Cutoff position.
    
    Returns:
        Fraction of samples where true positive is in top-K.
    """
    if not rankings:
        return 0.0
    hits = sum(1 for r in rankings if r <= k)
    return hits / len(rankings)


def ndcg_at_k(rankings: List[int], k: int) -> float:
    """
    Compute NDCG @ K for a single relevant item per query.
    
    When there's exactly 1 relevant item, ideal DCG = 1/log2(2) = 1.0,
    so NDCG = 1/log2(rank+1) if rank <= k, else 0.
    
    Args:
        rankings: List of ranks of the true positive item (1-indexed).
        k: Cutoff position.
    
    Returns:
        Average NDCG@K across all samples.
    """
    if not rankings:
        return 0.0
    ndcgs = []
    for r in rankings:
        if r <= k:
            ndcgs.append(1.0 / np.log2(r + 1))
        else:
            ndcgs.append(0.0)
    return np.mean(ndcgs)


def mrr(rankings: List[int]) -> float:
    """
    Compute Mean Reciprocal Rank.
    
    Args:
        rankings: List of ranks of the true positive item (1-indexed).
    
    Returns:
        Average of 1/rank across all samples.
    """
    if not rankings:
        return 0.0
    return np.mean([1.0 / r for r in rankings])


def evaluate_all(rankings: List[int], k_values: List[int] = [5, 10]) -> Dict[str, float]:
    """
    Compute all metrics at once.
    
    Args:
        rankings: List of ranks of the true positive item (1-indexed).
        k_values: List of K values for HR@K and NDCG@K.
    
    Returns:
        Dictionary of metric_name -> value.
    """
    results = {}
    for k in k_values:
        results[f"HR@{k}"] = hit_rate_at_k(rankings, k)
        results[f"NDCG@{k}"] = ndcg_at_k(rankings, k)
    results["MRR"] = mrr(rankings)
    return results


def print_metrics(metrics: Dict[str, float], model_name: str = "Model"):
    """Pretty-print evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"  {model_name} Results")
    print(f"{'='*50}")
    for name, value in metrics.items():
        print(f"  {name:12s}: {value:.4f}")
    print(f"{'='*50}")


# ──────────────────────────────────────────────
# I/O Helpers
# ──────────────────────────────────────────────

def save_pickle(obj: Any, filepath: str):
    """Save an object to a pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    print(f"  Saved: {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load an object from a pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_json(obj: Any, filepath: str):
    """Save an object to a JSON file."""
    with open(filepath, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"  Saved: {filepath}")


def load_json(filepath: str) -> Any:
    """Load an object from a JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


# ──────────────────────────────────────────────
# Feature Helpers
# ──────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def genre_string_to_vector(genre_string: str, genre_to_idx: Dict[str, int], num_genres: int) -> np.ndarray:
    """
    Convert a pipe-separated genre string to a multi-hot vector.
    
    Args:
        genre_string: e.g., "Action|Adventure|Comedy"
        genre_to_idx: Mapping from genre name to index.
        num_genres: Total number of genres.
    
    Returns:
        Multi-hot numpy array of shape (num_genres,).
    """
    vec = np.zeros(num_genres, dtype=np.float32)
    for genre in genre_string.split("|"):
        genre = genre.strip()
        if genre in genre_to_idx:
            vec[genre_to_idx[genre]] = 1.0
    return vec
