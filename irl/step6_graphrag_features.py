"""
Step 6: Build GraphRAG Knowledge Graph and Compute Graph-Based Features

Phase 2: Adds 4 new features on top of the 44 flat features from Phase 0.

Graph structure:
  - Movie nodes (from movies.csv)
  - Genre nodes (from movies.csv genres)  
  - Concept/Tag nodes (from tags.csv, filtered by frequency)
  - Movie → Genre edges
  - Movie → Concept edges
  - Movie ↔ Movie edges (shared concepts co-occurrence)

New features per (user, candidate_movie) pair:
  1. User-retrieval similarity: TF-IDF cosine between user's history text and candidate text
  2. Community support: fraction of similar users who rated candidate ≥ 4
  3. Shared concept count: number of tags/concepts shared between user history and candidate
  4. Community avg rating: average rating of candidate among similar users

Outputs:
  - graph object (networkx)
  - user similarity matrix  
  - augmented feature matrices (48-dim) for train/valid/test
"""

import pandas as pd
import numpy as np
import networkx as nx
import os
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import config
from utils import load_pickle, save_pickle


# ══════════════════════════════════════════════
# Part A: Build the Knowledge Graph
# ══════════════════════════════════════════════

def build_knowledge_graph(movies_df, tags_df, train_df):
    """
    Build a heterogeneous knowledge graph from MovieLens data.
    
    Node types: movie, genre, concept
    Edge types: movie-genre, movie-concept, movie-movie (co-occurrence)
    """
    print("\n[6.1] Building knowledge graph...")
    G = nx.Graph()
    
    # --- Genre nodes ---
    for genre in config.ALL_GENRES:
        G.add_node(f"genre:{genre}", node_type="genre", name=genre)
    
    # --- Movie nodes + Movie→Genre edges ---
    movie_ids_in_train = set(train_df['movieId'].unique())
    movies_added = 0
    for _, row in movies_df.iterrows():
        mid = row['movieId']
        if mid not in movie_ids_in_train:
            continue  # Only include movies that appear in training data
        
        G.add_node(f"movie:{mid}", node_type="movie", 
                    title=row['title'], genres=row['genres'])
        
        for genre in row['genres'].split('|'):
            genre = genre.strip()
            if genre in config.GENRE_TO_IDX:
                G.add_edge(f"movie:{mid}", f"genre:{genre}", edge_type="has_genre")
        movies_added += 1
    
    print(f"  Movie nodes: {movies_added}")
    print(f"  Genre nodes: {len(config.ALL_GENRES)}")
    
    # --- Concept/Tag nodes + Movie→Concept edges ---
    # Filter tags by frequency
    tag_counts = tags_df['tag'].str.lower().value_counts()
    valid_tags = set(tag_counts[tag_counts >= config.MIN_TAG_FREQ].index)
    
    concept_nodes = set()
    movie_concept_edges = 0
    
    for _, row in tags_df.iterrows():
        mid = row['movieId']
        tag = str(row['tag']).lower().strip()
        
        if tag not in valid_tags:
            continue
        if f"movie:{mid}" not in G:
            continue
        
        concept_id = f"concept:{tag}"
        if concept_id not in concept_nodes:
            G.add_node(concept_id, node_type="concept", name=tag)
            concept_nodes.add(concept_id)
        
        if not G.has_edge(f"movie:{mid}", concept_id):
            G.add_edge(f"movie:{mid}", concept_id, edge_type="has_concept")
            movie_concept_edges += 1
    
    print(f"  Concept nodes: {len(concept_nodes)}")
    print(f"  Movie→Concept edges: {movie_concept_edges}")
    
    # --- Movie↔Movie edges (shared concepts, at least 2 shared) ---
    # Build concept→movies index
    concept_to_movies = defaultdict(set)
    for node in G.nodes():
        if node.startswith("concept:"):
            for neighbor in G.neighbors(node):
                if neighbor.startswith("movie:"):
                    concept_to_movies[node].add(neighbor)
    
    movie_movie_edges = 0
    seen_pairs = set()
    for concept, movie_set in concept_to_movies.items():
        movie_list = sorted(movie_set)
        for i in range(len(movie_list)):
            for j in range(i + 1, len(movie_list)):
                pair = (movie_list[i], movie_list[j])
                if pair not in seen_pairs:
                    # Count shared concepts
                    shared = len(set(G.neighbors(pair[0])) & set(G.neighbors(pair[1])) 
                                - {n for n in G.nodes() if G.nodes[n].get('node_type') == 'genre'})
                    if shared >= 2:
                        G.add_edge(pair[0], pair[1], edge_type="similar_movies", 
                                  shared_concepts=shared)
                        movie_movie_edges += 1
                    seen_pairs.add(pair)
    
    print(f"  Movie↔Movie edges (≥2 shared concepts): {movie_movie_edges}")
    
    total_nodes = G.number_of_nodes()
    total_edges = G.number_of_edges()
    print(f"  Total graph: {total_nodes} nodes, {total_edges} edges")
    
    return G


# ══════════════════════════════════════════════
# Part B: Build Movie Text Representations for TF-IDF
# ══════════════════════════════════════════════

def build_movie_texts(movies_df, tags_df, movie_ids):
    """
    Build a text representation for each movie combining title, genres, and tags.
    
    Example: "Toy Story Adventure Animation Children Comedy Fantasy pixar toys friendship"
    """
    print("\n[6.2] Building movie text representations...")
    
    # Collect tags per movie
    movie_tags = defaultdict(list)
    for _, row in tags_df.iterrows():
        mid = row['movieId']
        if mid in movie_ids:
            movie_tags[mid].append(str(row['tag']).lower().strip())
    
    movie_texts = {}
    for mid in movie_ids:
        parts = []
        
        # Title (strip year)
        title_row = movies_df[movies_df['movieId'] == mid]
        if len(title_row) > 0:
            title = title_row.iloc[0]['title']
            # Remove year like (1995)
            import re
            title_clean = re.sub(r'\(\d{4}\)', '', title).strip()
            parts.append(title_clean)
            
            # Genres
            genres = title_row.iloc[0]['genres'].replace('|', ' ')
            parts.append(genres)
        
        # Tags
        if mid in movie_tags:
            parts.extend(movie_tags[mid][:10])  # Top 10 tags per movie
        
        movie_texts[mid] = ' '.join(parts)
    
    n_with_tags = sum(1 for mid in movie_ids if mid in movie_tags)
    print(f"  Movies with text: {len(movie_texts)}")
    print(f"  Movies with tags: {n_with_tags}")
    
    return movie_texts


def build_tfidf_index(movie_texts, movie_ids):
    """
    Build TF-IDF index over movie texts for similarity computation.
    
    Returns:
        vectorizer: fitted TfidfVectorizer
        tfidf_matrix: sparse matrix of shape (n_movies, n_features)
        movie_id_to_idx: mapping from movieId to row index
    """
    print("\n[6.3] Building TF-IDF index...")
    
    # Ensure consistent ordering
    ordered_ids = sorted(movie_ids)
    texts = [movie_texts.get(mid, '') for mid in ordered_ids]
    
    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        stop_words='english',
        min_df=2,
        max_df=0.95,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    movie_id_to_idx = {mid: i for i, mid in enumerate(ordered_ids)}
    
    print(f"  TF-IDF matrix: {tfidf_matrix.shape}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return vectorizer, tfidf_matrix, movie_id_to_idx


# ══════════════════════════════════════════════
# Part C: User Similarity (Community Detection)
# ══════════════════════════════════════════════

def build_user_similarity(trajectories, movie_genres):
    """
    Compute user similarity based on genre preference vectors.
    Returns a dict: user_id -> list of (similar_user_id, similarity_score).
    """
    print("\n[6.4] Computing user similarity (community structure)...")
    
    user_ids = sorted(trajectories.keys())
    n_users = len(user_ids)
    
    # Build genre profile for each user
    user_genre_profiles = np.zeros((n_users, config.NUM_GENRES), dtype=np.float32)
    for i, uid in enumerate(user_ids):
        traj = trajectories[uid]
        for mid, ts, rating in traj:
            if mid in movie_genres:
                user_genre_profiles[i] += movie_genres[mid]
        row_sum = user_genre_profiles[i].sum()
        if row_sum > 0:
            user_genre_profiles[i] /= row_sum
    
    # Compute pairwise cosine similarity
    sim_matrix = cosine_similarity(user_genre_profiles)
    
    # For each user, get top-K similar users (excluding self)
    user_similar = {}
    for i, uid in enumerate(user_ids):
        sims = sim_matrix[i].copy()
        sims[i] = -1  # exclude self
        top_k_idx = np.argsort(-sims)[:config.USER_SIMILARITY_TOP_K]
        user_similar[uid] = [(user_ids[j], float(sims[j])) for j in top_k_idx]
    
    # Stats
    avg_top_sim = np.mean([user_similar[uid][0][1] for uid in user_ids])
    print(f"  Users: {n_users}")
    print(f"  Top-K similar users per user: {config.USER_SIMILARITY_TOP_K}")
    print(f"  Average top-1 similarity: {avg_top_sim:.4f}")
    
    return user_similar


# ══════════════════════════════════════════════
# Part D: Build User Interaction Index for Community Features
# ══════════════════════════════════════════════

def build_user_rating_index(ratings_file, valid_users, valid_movies):
    """
    Build index: movie_id -> dict of {user_id: rating} for community features.
    Only includes filtered users and movies.
    """
    print("\n[6.5] Building user-movie rating index...")
    
    from utils import load_ratings
    ratings = load_ratings(ratings_file, config.DATA_FORMAT)
    ratings = ratings[
        ratings['userId'].isin(valid_users) &
        ratings['movieId'].isin(valid_movies)
    ]
    
    # movie -> {user: rating}
    movie_user_ratings = defaultdict(dict)
    for _, row in ratings.iterrows():
        movie_user_ratings[row['movieId']][row['userId']] = row['rating']
    
    print(f"  Movies in index: {len(movie_user_ratings)}")
    
    return movie_user_ratings


# ══════════════════════════════════════════════
# Part E: Compute the 4 GraphRAG Features
# ══════════════════════════════════════════════

def compute_user_history_tfidf(user_movie_ids, tfidf_matrix, movie_id_to_idx):
    """Get average TF-IDF vector for a user's history movies."""
    indices = [movie_id_to_idx[mid] for mid in user_movie_ids if mid in movie_id_to_idx]
    if not indices:
        return None
    vectors = tfidf_matrix[indices]
    avg = vectors.mean(axis=0)
    # Convert from np.matrix to np.ndarray if needed (sparse mean returns matrix)
    return np.asarray(avg).flatten()


def precompute_tfidf_dense(tfidf_matrix, movie_id_to_idx):
    """
    Convert sparse TF-IDF matrix to a dense dict for fast per-movie lookup.
    Returns: dict[movieId -> np.ndarray of shape (n_features,)]
    """
    dense = {}
    for mid, idx in movie_id_to_idx.items():
        dense[mid] = np.asarray(tfidf_matrix[idx].todense()).flatten()
    return dense


def precompute_movie_concepts(G, movie_ids):
    """
    Precompute concept sets for all movies.
    Returns: dict[movieId -> set of concept strings]
    """
    result = {}
    for mid in movie_ids:
        node = f"movie:{mid}"
        if node in G:
            result[mid] = {n.replace("concept:", "") for n in G.neighbors(node) 
                          if n.startswith("concept:")}
        else:
            result[mid] = set()
    return result


def get_movie_concepts(G, movie_id):
    """Get all concept nodes connected to a movie."""
    node = f"movie:{movie_id}"
    if node not in G:
        return set()
    return {n.replace("concept:", "") for n in G.neighbors(node) 
            if n.startswith("concept:")}


def compute_graphrag_features_for_sample(
    user_history_movies,  # list of movieIds in user's history
    candidate_movie_id,
    user_tfidf_vec,       # precomputed user TF-IDF vector or None
    tfidf_dense,          # precomputed dict[movieId -> dense tfidf vector]
    user_similar,         # {uid: [(sim_uid, score), ...]}
    user_id,
    movie_user_ratings,   # {movieId: {userId: rating}}
    movie_concepts_cache, # precomputed dict[movieId -> set of concepts]
    user_concepts_cache,  # precomputed set of concepts for this user's history
):
    """
    Compute 4 GraphRAG features for a (user, candidate) pair.
    Uses precomputed data for speed.
    
    Returns: np.ndarray of shape (4,)
      [0] user_retrieval_sim:   TF-IDF cosine between user history and candidate
      [1] community_support:    fraction of similar users who rated candidate >= 4
      [2] shared_concept_count: number of tags/concepts shared
      [3] community_avg_rating: average rating from similar users
    """
    features = np.zeros(4, dtype=np.float32)
    
    # ── Feature 1: User-retrieval TF-IDF cosine ──
    if user_tfidf_vec is not None and candidate_movie_id in tfidf_dense:
        cand_vec = tfidf_dense[candidate_movie_id]
        norm_u = np.linalg.norm(user_tfidf_vec)
        norm_c = np.linalg.norm(cand_vec)
        if norm_u > 0 and norm_c > 0:
            features[0] = float(np.dot(user_tfidf_vec, cand_vec) / (norm_u * norm_c))
    
    # ── Feature 2: Community support ──
    if user_id in user_similar:
        similar_users = user_similar[user_id]
        cand_ratings = movie_user_ratings.get(candidate_movie_id, {})
        
        n_sim_rated = 0
        n_sim_positive = 0
        for sim_uid, sim_score in similar_users:
            if sim_uid in cand_ratings:
                n_sim_rated += 1
                if cand_ratings[sim_uid] >= config.POSITIVE_THRESHOLD:
                    n_sim_positive += 1
        
        if n_sim_rated > 0:
            features[1] = n_sim_positive / n_sim_rated
    
    # ── Feature 3: Shared concept count ──
    cand_concepts = movie_concepts_cache.get(candidate_movie_id, set())
    shared = user_concepts_cache & cand_concepts
    features[2] = len(shared)
    
    # ── Feature 4: Community average rating ──
    if user_id in user_similar:
        similar_users = user_similar[user_id]
        cand_ratings = movie_user_ratings.get(candidate_movie_id, {})
        
        weighted_sum = 0.0
        weight_total = 0.0
        for sim_uid, sim_score in similar_users:
            if sim_uid in cand_ratings:
                weighted_sum += sim_score * cand_ratings[sim_uid]
                weight_total += sim_score
        
        if weight_total > 0:
            features[3] = weighted_sum / weight_total
    
    return features


def augment_samples_with_graphrag(
    samples,
    trajectories,
    G, tfidf_matrix, movie_id_to_idx,
    user_similar,
    movie_user_ratings,
    candidate_pool,
    split_name="train",
):
    """
    Augment existing feature matrices by appending 4 GraphRAG features.
    
    For train samples: we need to reconstruct which movies were candidates.
    Since we don't store candidate IDs, we'll recompute the graph features 
    using a different approach — recompute from the stored flat features.
    
    Actually, we need the candidate movie IDs to compute graph features.
    So we need to re-build the samples with candidate IDs preserved.
    """
    print(f"\n[6.{split_name}] Computing GraphRAG features for {split_name}...")
    
    old_features = samples['features']  # (N, 100, 44)
    N, C, D = old_features.shape
    
    # We need candidate movie IDs — they weren't saved in Phase 0.
    # For eval samples, we saved user_ids. We need to re-derive candidate lists.
    # Rather than re-derive, let's just compute what we can from the graph.
    # 
    # PROBLEM: We don't have candidate movie IDs stored.
    # SOLUTION: Re-run the candidate construction with the same seed,
    # preserving the movie IDs this time.
    
    print(f"  This requires re-constructing candidate movie IDs (same random seed).")
    print(f"  Samples to process: {N}")
    
    return None  # Placeholder — see main() for the actual implementation


def build_augmented_eval_samples(
    eval_df,
    trajectories,
    movie_genres,
    movie_popularity,
    candidate_pool,
    tfidf_matrix, movie_id_to_idx,
    tfidf_dense, movie_concepts_cache,
    user_similar,
    movie_user_ratings,
    rng,
    split_name="eval",
):
    """
    Rebuild eval samples with the original 44 features + 4 GraphRAG features = 48 total.
    Uses the same random seed as Phase 0 to produce identical candidates,
    then computes additional graph features.
    """
    from step2_build_features import (
        compute_user_state, compute_action_features, make_full_feature, sample_negatives
    )
    
    print(f"\n[6.{split_name}] Building augmented {split_name} samples (48-dim)...")
    
    all_features = []
    all_labels = []
    all_positive_idx = []
    user_ids = []
    
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1  # 100
    feat_dim = config.GRAPHRAG_FEATURE_DIM  # 48
    
    for row_i, (_, row) in enumerate(eval_df.iterrows()):
        user_id = row['userId']
        target_movie = row['movieId']
        target_ts = row['timestamp']
        
        # Get trajectory
        traj = trajectories.get(user_id, [])
        history_movies = [m for m, t, r in traj]
        history_timestamps = [t for m, t, r in traj]
        history_set = set(history_movies)
        
        # Precompute user-level data
        user_tfidf_vec = compute_user_history_tfidf(history_movies, tfidf_matrix, movie_id_to_idx)
        user_concepts = set()
        for mid in history_movies:
            user_concepts.update(movie_concepts_cache.get(mid, set()))
        
        # User state (same as step2)
        user_state = compute_user_state(
            history_movies, history_timestamps, target_ts, movie_genres
        )
        
        # Sample negatives (SAME rng state as step2)
        negatives = sample_negatives(
            target_movie, history_set, candidate_pool,
            config.NUM_NEGATIVE_CANDIDATES, rng
        )
        
        # Build candidate list (same logic as step2)
        candidates = negatives.copy()
        pos_idx = rng.randint(0, n_candidates)
        candidates.insert(pos_idx, target_movie)
        
        # Compute features for each candidate
        sample_features = np.zeros((n_candidates, feat_dim), dtype=np.float32)
        sample_labels = np.zeros(n_candidates, dtype=np.float32)
        
        for i, mid in enumerate(candidates):
            # Original 44 features
            action_feat = compute_action_features(mid, movie_genres, movie_popularity)
            flat_feat = make_full_feature(user_state, action_feat)  # (44,)
            
            # 4 GraphRAG features
            graph_feat = compute_graphrag_features_for_sample(
                history_movies, mid,
                user_tfidf_vec, tfidf_dense,
                user_similar, user_id,
                movie_user_ratings,
                movie_concepts_cache, user_concepts,
            )  # (4,)
            
            sample_features[i] = np.concatenate([flat_feat, graph_feat])
        
        sample_labels[pos_idx] = 1.0
        
        all_features.append(sample_features)
        all_labels.append(sample_labels)
        all_positive_idx.append(pos_idx)
        user_ids.append(user_id)
    
    result = {
        'features': np.array(all_features),        # (n_users, 100, 48)
        'labels': np.array(all_labels),              # (n_users, 100)
        'positive_idx': np.array(all_positive_idx),  # (n_users,)
        'user_ids': user_ids,
    }
    
    print(f"  {split_name} samples: {result['features'].shape}")
    return result


def build_augmented_train_samples(
    trajectories,
    movie_genres,
    movie_popularity,
    candidate_pool,
    tfidf_matrix, movie_id_to_idx,
    tfidf_dense, movie_concepts_cache,
    user_similar,
    movie_user_ratings,
    rng,
):
    """
    Rebuild train samples from trajectories with 48-dim features.
    Uses same random seed as Phase 0.
    """
    from step2_build_features import (
        compute_user_state, compute_action_features, make_full_feature, sample_negatives
    )
    
    print(f"\n[6.train] Building augmented training samples (48-dim)...")
    
    all_features = []
    all_labels = []
    all_positive_idx = []
    
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1
    feat_dim = config.GRAPHRAG_FEATURE_DIM  # 48
    
    total_users = len(trajectories)
    processed_users = 0
    
    for user_id, traj in trajectories.items():
        if len(traj) < 2:
            continue
        
        processed_users += 1
        if processed_users % 100 == 0:
            print(f"    Processing user {processed_users}/{total_users}...")
        
        for t in range(1, len(traj)):
            history_movies = [m for m, ts, r in traj[:t]]
            history_timestamps = [ts for m, ts, r in traj[:t]]
            history_set = set(history_movies)
            current_ts = traj[t][1]
            target_movie = traj[t][0]
            
            # Precompute user-level data for this timestep
            user_tfidf_vec = compute_user_history_tfidf(history_movies, tfidf_matrix, movie_id_to_idx)
            user_concepts = set()
            for mid in history_movies:
                user_concepts.update(movie_concepts_cache.get(mid, set()))
            
            user_state = compute_user_state(
                history_movies, history_timestamps, current_ts, movie_genres
            )
            
            negatives = sample_negatives(
                target_movie, history_set, candidate_pool,
                config.NUM_NEGATIVE_CANDIDATES, rng
            )
            
            candidates = negatives.copy()
            pos_idx = rng.randint(0, n_candidates)
            candidates.insert(pos_idx, target_movie)
            
            sample_features = np.zeros((n_candidates, feat_dim), dtype=np.float32)
            sample_labels = np.zeros(n_candidates, dtype=np.float32)
            
            for i, mid in enumerate(candidates):
                action_feat = compute_action_features(mid, movie_genres, movie_popularity)
                flat_feat = make_full_feature(user_state, action_feat)
                
                graph_feat = compute_graphrag_features_for_sample(
                    history_movies, mid,
                    user_tfidf_vec, tfidf_dense,
                    user_similar, user_id,
                    movie_user_ratings,
                    movie_concepts_cache, user_concepts,
                )
                
                sample_features[i] = np.concatenate([flat_feat, graph_feat])
            
            sample_labels[pos_idx] = 1.0
            
            all_features.append(sample_features)
            all_labels.append(sample_labels)
            all_positive_idx.append(pos_idx)
    
    result = {
        'features': np.array(all_features),
        'labels': np.array(all_labels),
        'positive_idx': np.array(all_positive_idx),
    }
    
    print(f"  Training samples: {result['features'].shape}")
    return result
    
    print(f"  Training samples: {result['features'].shape}")
    return result


def main():
    print("=" * 60)
    print("  Step 6: GraphRAG Knowledge Graph + Features (Phase 2)")
    print("=" * 60)
    
    # Load Phase 0 outputs
    print("\n[6.0] Loading Phase 0 outputs...")
    train_df = load_pickle(os.path.join(config.OUTPUT_DIR, "train_df.pkl"))
    valid_df = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_df.pkl"))
    test_df = load_pickle(os.path.join(config.OUTPUT_DIR, "test_df.pkl"))
    trajectories = load_pickle(os.path.join(config.OUTPUT_DIR, "trajectories.pkl"))
    movie_popularity = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_popularity.pkl"))
    movie_genres = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_genres.pkl"))
    candidate_pool = load_pickle(os.path.join(config.OUTPUT_DIR, "candidate_pool.pkl"))
    
    # Load raw data for graph construction
    from utils import load_movies, load_tags
    movies_df = load_movies(config.MOVIES_FILE, config.DATA_FORMAT)
    tags_df = load_tags(config.TAGS_FILE, config.DATA_FORMAT)
    
    # ── Part A: Build knowledge graph ──
    G = build_knowledge_graph(movies_df, tags_df, train_df)
    
    # ── Part B: Build TF-IDF index ──
    movie_ids = set(candidate_pool)
    movie_texts = build_movie_texts(movies_df, tags_df, movie_ids)
    vectorizer, tfidf_matrix, movie_id_to_idx = build_tfidf_index(movie_texts, movie_ids)
    
    # ── Part C: Build user similarity ──
    user_similar = build_user_similarity(trajectories, movie_genres)
    
    # ── Part D: Build rating index ──
    valid_users = set(trajectories.keys())
    valid_movies = movie_ids
    movie_user_ratings = build_user_rating_index(
        config.RATINGS_FILE, valid_users, valid_movies
    )
    
    # ── Part E: Precompute expensive lookups ──
    print("\n[6.6] Precomputing TF-IDF dense vectors and concept caches...")
    tfidf_dense = precompute_tfidf_dense(tfidf_matrix, movie_id_to_idx)
    movie_concepts_cache = precompute_movie_concepts(G, movie_ids)
    print(f"  TF-IDF dense vectors: {len(tfidf_dense)} movies")
    print(f"  Concept caches: {len(movie_concepts_cache)} movies")
    
    # ── Part F: Build augmented feature matrices ──
    # IMPORTANT: Use the same RNG seed sequence as Phase 0's step2
    rng = np.random.RandomState(config.RANDOM_SEED)
    
    train_samples_48 = build_augmented_train_samples(
        trajectories, movie_genres, movie_popularity, candidate_pool,
        tfidf_matrix, movie_id_to_idx,
        tfidf_dense, movie_concepts_cache,
        user_similar, movie_user_ratings, rng,
    )
    
    valid_samples_48 = build_augmented_eval_samples(
        valid_df, trajectories, movie_genres, movie_popularity, candidate_pool,
        tfidf_matrix, movie_id_to_idx,
        tfidf_dense, movie_concepts_cache,
        user_similar, movie_user_ratings, rng,
        split_name="valid",
    )
    
    test_samples_48 = build_augmented_eval_samples(
        test_df, trajectories, movie_genres, movie_popularity, candidate_pool,
        tfidf_matrix, movie_id_to_idx,
        tfidf_dense, movie_concepts_cache,
        user_similar, movie_user_ratings, rng,
        split_name="test",
    )
    
    # ── Save outputs ──
    print("\n[6.save] Saving Phase 2 outputs...")
    save_pickle(G, os.path.join(config.OUTPUT_DIR, "knowledge_graph.pkl"))
    save_pickle(user_similar, os.path.join(config.OUTPUT_DIR, "user_similar.pkl"))
    save_pickle(train_samples_48, os.path.join(config.OUTPUT_DIR, "train_samples_48.pkl"))
    save_pickle(valid_samples_48, os.path.join(config.OUTPUT_DIR, "valid_samples_48.pkl"))
    save_pickle(test_samples_48, os.path.join(config.OUTPUT_DIR, "test_samples_48.pkl"))
    
    # ── Summary stats on new features ──
    print("\n[6.stats] GraphRAG feature statistics (train set)...")
    train_feat = train_samples_48['features']
    for i, name in enumerate(['user_retrieval_sim', 'community_support', 
                               'shared_concepts', 'community_avg_rating']):
        col = train_feat[:, :, 44 + i].flatten()
        nonzero = (col != 0).mean()
        print(f"  {name:25s}: mean={col.mean():.4f}, std={col.std():.4f}, "
              f"nonzero={nonzero*100:.1f}%")
    
    print("\n" + "=" * 60)
    print("  Step 6 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
