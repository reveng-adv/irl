"""
Step 8: LLM Ranker — Architecture C: IRL filters top-10 → LLM re-ranks

Pipeline:
1. Load IRL-MLP model (GraphRAG 48-dim) from Phase 2
2. Load test samples (608 users × 100 candidates)
3. For each test sample:
   a. IRL scores all 100 candidates → select top-10
   b. Build personalized prompt for each of the 10 candidates
   c. Call OpenAI API → LLM scores each candidate (1–5)
   d. Final ranking from LLM scores (ties broken by IRL score)
4. Evaluate and compare:
   - IRL-only (MLP, from Phase 2)
   - LLM-only (random top-10, no IRL filtering)
   - IRL→LLM (Architecture C, our method)

Features:
- Response caching: LLM responses saved to disk, never re-queried
- Cost estimation: prints estimated cost before running
- Rate limiting: configurable delay between API calls
- Graceful error handling: retries + fallback to IRL score on failure
"""

import numpy as np
import os
import json
import time
import re
import hashlib
from typing import Dict, List, Tuple, Optional
import pandas as pd

import config
from utils import (
    load_pickle, save_pickle, save_json, load_json,
    evaluate_all, print_metrics, load_movies, load_tags
)
from step4_irl_reward import MLPRewardModel, prescale_features, rank_with_reward_prescaled
from sklearn.preprocessing import StandardScaler


# ══════════════════════════════════════════════
# LLM API Client
# ══════════════════════════════════════════════

class LLMClient:
    """OpenAI API client with caching and rate limiting."""
    
    def __init__(self, model: str, cache_dir: str):
        self.model = model
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # Load cache
        self.cache_file = os.path.join(cache_dir, "llm_cache.json")
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'r') as f:
                self.cache = json.load(f)
            print(f"  Loaded LLM cache: {len(self.cache)} entries")
        else:
            self.cache = {}
        
        self.api_calls = 0
        self.cache_hits = 0
        
        # Import openai
        try:
            import openai
            self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
            self.available = True
        except ImportError:
            print("  WARNING: openai package not installed. Install with: pip install openai")
            self.available = False
        except Exception as e:
            print(f"  WARNING: OpenAI client init failed: {e}")
            self.available = False
    
    def _cache_key(self, prompt: str) -> str:
        """Generate cache key from prompt hash."""
        return hashlib.md5(prompt.encode()).hexdigest()
    
    def score(self, prompt: str) -> Optional[float]:
        """
        Send prompt to LLM, return parsed score (1-5).
        Uses cache if available. Returns None on failure.
        """
        key = self._cache_key(prompt)
        
        # Check cache
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        
        if not self.available:
            return None
        
        # Call API
        for attempt in range(config.LLM_MAX_RETRIES):
            try:
                # GPT-5+ models use max_completion_tokens; older models use max_tokens
                token_param = {}
                if '5' in self.model or '4.1' in self.model:
                    token_param['max_completion_tokens'] = config.LLM_MAX_TOKENS
                else:
                    token_param['max_tokens'] = config.LLM_MAX_TOKENS
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": (
                            "You are a movie recommendation scoring system. "
                            "Given a user profile and a candidate movie, rate how likely "
                            "the user would enjoy this movie. Answer with ONLY a single "
                            "number from 1 to 5 (1=very unlikely, 5=very likely). "
                            "No explanation, just the number."
                        )},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=config.LLM_TEMPERATURE,
                    **token_param,
                    timeout=30,
                )
                
                raw = response.choices[0].message.content.strip()
                score = self._parse_score(raw)
                
                if score is not None:
                    self.cache[key] = score
                    self.api_calls += 1
                    
                    # Rate limit
                    time.sleep(config.LLM_RATE_LIMIT_DELAY)
                    return score
                
            except Exception as e:
                if attempt < config.LLM_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print(f"    API failed after {config.LLM_MAX_RETRIES} retries: {e}")
        
        return None
    
    def _parse_score(self, raw: str) -> Optional[float]:
        """Parse LLM response to extract a score 1-5."""
        # Try to find a number 1-5
        match = re.search(r'[1-5]', raw)
        if match:
            return float(match.group())
        
        # Try float
        try:
            val = float(raw)
            if 1 <= val <= 5:
                return val
        except ValueError:
            pass
        
        return None
    
    def save_cache(self):
        """Persist cache to disk."""
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f)
        print(f"  LLM cache saved: {len(self.cache)} entries")
    
    def stats(self) -> str:
        return (f"API calls: {self.api_calls}, "
                f"Cache hits: {self.cache_hits}, "
                f"Cache size: {len(self.cache)}")


# ══════════════════════════════════════════════
# Prompt Builder
# ══════════════════════════════════════════════

class PromptBuilder:
    """Builds personalized prompts for LLM scoring."""
    
    def __init__(self, movies_df, tags_df, trajectories, movie_genres, user_similar):
        self.movies_df = movies_df.set_index('movieId')
        self.trajectories = trajectories
        self.movie_genres = movie_genres
        self.user_similar = user_similar
        
        # Build tag index: movieId -> list of tags
        self.movie_tags = {}
        for _, row in tags_df.iterrows():
            mid = row['movieId']
            tag = str(row['tag']).lower().strip()
            if mid not in self.movie_tags:
                self.movie_tags[mid] = []
            self.movie_tags[mid].append(tag)
    
    def _get_movie_info(self, movie_id: int) -> dict:
        """Get movie title, genres, tags."""
        info = {'id': movie_id, 'title': '?', 'genres': '?', 'tags': []}
        if movie_id in self.movies_df.index:
            row = self.movies_df.loc[movie_id]
            info['title'] = row['title']
            info['genres'] = row['genres'].replace('|', ', ')
        info['tags'] = self.movie_tags.get(movie_id, [])[:5]
        return info
    
    def _get_user_profile(self, user_id: int) -> dict:
        """Build user profile from trajectory."""
        traj = self.trajectories.get(user_id, [])
        
        if not traj:
            return {'genres': {}, 'recent': [], 'count': 0}
        
        # Genre distribution
        genre_counts = {}
        for mid, ts, rating in traj:
            if mid in self.movie_genres:
                vec = self.movie_genres[mid]
                for i, g in enumerate(config.ALL_GENRES):
                    if vec[i] > 0:
                        genre_counts[g] = genre_counts.get(g, 0) + 1
        
        total = sum(genre_counts.values())
        genre_pcts = {g: round(c / total * 100) 
                      for g, c in sorted(genre_counts.items(), key=lambda x: -x[1])[:5]}
        
        # Recent high-rated movies (last 5 in trajectory)
        recent = []
        for mid, ts, rating in traj[-5:]:
            info = self._get_movie_info(mid)
            recent.append(f'"{info["title"]}"')
        
        return {
            'genres': genre_pcts,
            'recent': recent,
            'count': len(traj),
        }
    
    def _get_community_context(self, user_id: int, candidate_id: int) -> str:
        """Get community context for a candidate movie."""
        if user_id not in self.user_similar:
            return ""
        
        similar_users = self.user_similar[user_id]
        # Find similar users who have this movie in their trajectory
        similar_who_watched = []
        for sim_uid, sim_score in similar_users[:10]:
            sim_traj = self.trajectories.get(sim_uid, [])
            for mid, ts, rating in sim_traj:
                if mid == candidate_id:
                    similar_who_watched.append(sim_score)
                    break
        
        if similar_who_watched:
            return (f"{len(similar_who_watched)} of top-10 similar users "
                    f"enjoyed this movie")
        return ""
    
    def build_prompt(self, user_id: int, candidate_id: int, 
                     irl_score: float = None) -> str:
        """
        Build a personalized prompt for scoring a candidate movie.
        """
        profile = self._get_user_profile(user_id)
        movie = self._get_movie_info(candidate_id)
        community = self._get_community_context(user_id, candidate_id)
        
        # Build prompt
        parts = []
        
        # User profile
        parts.append("USER PROFILE:")
        if profile['genres']:
            genre_str = ", ".join(f"{g} ({p}%)" for g, p in profile['genres'].items())
            parts.append(f"  Preferred genres: {genre_str}")
        parts.append(f"  Total movies rated positively: {profile['count']}")
        if profile['recent']:
            parts.append(f"  Recently enjoyed: {', '.join(profile['recent'])}")
        
        # Community
        if community:
            parts.append(f"\nCOMMUNITY: {community}")
        
        # Candidate
        parts.append(f"\nCANDIDATE MOVIE:")
        parts.append(f"  Title: {movie['title']}")
        parts.append(f"  Genres: {movie['genres']}")
        if movie['tags']:
            parts.append(f"  Tags: {', '.join(movie['tags'])}")
        
        # IRL confidence
        if irl_score is not None:
            confidence = "high" if irl_score > 0.7 else "medium" if irl_score > 0.4 else "low"
            parts.append(f"  Behavioral model confidence: {confidence} ({irl_score:.2f})")
        
        parts.append("\nHow likely would this user enjoy this movie? (1-5)")
        
        return "\n".join(parts)


# ══════════════════════════════════════════════
# IRL Pre-filtering
# ══════════════════════════════════════════════

def irl_filter_top_k(irl_model, features_scaled, positive_idx, k=10):
    """
    Use IRL model to select top-K candidates per sample.
    
    Returns:
        top_k_indices: (N, K) indices into the 100-candidate array
        top_k_rewards: (N, K) IRL reward scores
        positive_in_top_k: (N,) boolean — is the true positive in top-K?
    """
    N = features_scaled.shape[0]
    top_k_indices = np.zeros((N, k), dtype=int)
    top_k_rewards = np.zeros((N, k), dtype=float)
    positive_in_top_k = np.zeros(N, dtype=bool)
    
    for i in range(N):
        rewards = irl_model.reward(features_scaled[i])
        sorted_idx = np.argsort(-rewards)
        top_k = sorted_idx[:k]
        
        top_k_indices[i] = top_k
        top_k_rewards[i] = rewards[top_k]
        positive_in_top_k[i] = positive_idx[i] in top_k
    
    return top_k_indices, top_k_rewards, positive_in_top_k


def random_filter_top_k(N, n_candidates=100, k=10, seed=42):
    """Random baseline: select random K candidates (no IRL)."""
    rng = np.random.RandomState(seed)
    top_k_indices = np.zeros((N, k), dtype=int)
    for i in range(N):
        top_k_indices[i] = rng.choice(n_candidates, size=k, replace=False)
    return top_k_indices


def graphrag_filter_top_k(features, positive_idx, k=10):
    """
    Use GraphRAG features to select top-K candidates per sample.
    This mimics the original paper's approach: retrieve most relevant
    candidates via graph-based similarity, then let LLM rank them.
    
    Uses a combination of the 4 GraphRAG features (indices 44-47):
      [44] user_retrieval_sim (TF-IDF cosine)
      [45] community_support (fraction of similar users who liked it)
      [46] shared_concepts (tag overlap count)
      [47] community_avg_rating (weighted avg from similar users)
    
    Score = weighted sum of normalized GraphRAG features.
    """
    N = features.shape[0]
    top_k_indices = np.zeros((N, k), dtype=int)
    top_k_scores = np.zeros((N, k), dtype=float)
    positive_in_top_k = np.zeros(N, dtype=bool)
    
    for i in range(N):
        # Extract the 4 GraphRAG features for all 100 candidates
        user_ret_sim = features[i, :, 44]       # TF-IDF cosine
        community_sup = features[i, :, 45]       # community support
        shared_concepts = features[i, :, 46]     # shared concept count
        community_avg = features[i, :, 47]       # community avg rating
        
        # Normalize each to [0, 1] range
        def norm(x):
            mn, mx = x.min(), x.max()
            if mx > mn:
                return (x - mn) / (mx - mn)
            return np.zeros_like(x)
        
        # Weighted combination (retrieval similarity most important)
        score = (0.4 * norm(user_ret_sim) + 
                 0.3 * norm(community_sup) + 
                 0.1 * norm(shared_concepts) + 
                 0.2 * norm(community_avg))
        
        sorted_idx = np.argsort(-score)
        top_k = sorted_idx[:k]
        
        top_k_indices[i] = top_k
        top_k_scores[i] = score[top_k]
        positive_in_top_k[i] = positive_idx[i] in top_k
    
    return top_k_indices, top_k_scores, positive_in_top_k


# ══════════════════════════════════════════════
# Reconstruct candidate movie IDs
# ══════════════════════════════════════════════

def reconstruct_test_candidates(test_df, trajectories, candidate_pool):
    """
    Re-derive the candidate movie IDs for each test sample
    using the same RNG seed as step2.
    
    Returns:
        list of (user_id, target_movie, candidates_list) tuples
    """
    from step2_build_features import sample_negatives
    
    # We need to replay the RNG exactly as in step2:
    # step2 processes: train samples, then valid, then test
    # So we need to advance the RNG through train + valid first.
    
    rng = np.random.RandomState(config.RANDOM_SEED)
    
    # Advance through train samples (same loop as step2)
    train_df = load_pickle(os.path.join(config.OUTPUT_DIR, "train_df.pkl"))
    valid_df = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_df.pkl"))
    
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1
    
    # Replay train RNG draws
    for user_id, traj in trajectories.items():
        if len(traj) < 2:
            continue
        for t in range(1, len(traj)):
            history_set = set(m for m, ts, r in traj[:t])
            target = traj[t][0]
            # These calls advance the RNG state (matching step2)
            sample_negatives(target, history_set, candidate_pool,
                           config.NUM_NEGATIVE_CANDIDATES, rng)
            rng.randint(0, n_candidates)  # pos_idx draw
    
    # Replay valid RNG draws
    for _, row in valid_df.iterrows():
        user_id = row['userId']
        target_movie = row['movieId']
        traj = trajectories.get(user_id, [])
        history_set = set(m for m, ts, r in traj)
        sample_negatives(target_movie, history_set, candidate_pool,
                        config.NUM_NEGATIVE_CANDIDATES, rng)
        rng.randint(0, n_candidates)
    
    # NOW we're at the test RNG state — reconstruct test candidates
    test_candidates = []
    for _, row in test_df.iterrows():
        user_id = row['userId']
        target_movie = row['movieId']
        traj = trajectories.get(user_id, [])
        history_set = set(m for m, ts, r in traj)
        
        negatives = sample_negatives(target_movie, history_set, candidate_pool,
                                     config.NUM_NEGATIVE_CANDIDATES, rng)
        candidates = negatives.copy()
        pos_idx = rng.randint(0, n_candidates)
        candidates.insert(pos_idx, target_movie)
        
        test_candidates.append({
            'user_id': user_id,
            'target_movie': target_movie,
            'pos_idx': pos_idx,
            'candidates': candidates,
        })
    
    return test_candidates


# ══════════════════════════════════════════════
# Main evaluation
# ══════════════════════════════════════════════

def evaluate_llm_ranking(
    test_candidates,
    top_k_indices,
    top_k_rewards,
    positive_idx,
    llm_client,
    prompt_builder,
    label="",
    include_irl_in_prompt=True,
):
    """
    Have LLM score the top-K candidates and produce final ranking.
    
    Returns rankings (1-indexed) of the positive item in the full 100-candidate set.
    """
    N = len(test_candidates)
    rankings = []
    llm_failures = 0
    
    n_samples = config.LLM_MAX_SAMPLES if config.LLM_MAX_SAMPLES else N
    n_samples = min(n_samples, N)
    
    print(f"\n  Scoring {n_samples} samples × {top_k_indices.shape[1]} candidates each...")
    
    for i in range(n_samples):
        tc = test_candidates[i]
        user_id = tc['user_id']
        pos = positive_idx[i]
        
        top_k = top_k_indices[i]
        irl_rewards = top_k_rewards[i] if top_k_rewards is not None else None
        
        # Normalize IRL rewards to [0, 1] for this sample
        if irl_rewards is not None:
            r_min, r_max = irl_rewards.min(), irl_rewards.max()
            if r_max > r_min:
                irl_norm = (irl_rewards - r_min) / (r_max - r_min)
            else:
                irl_norm = np.ones_like(irl_rewards) * 0.5
        else:
            irl_norm = None
        
        # Score each candidate in top-K with LLM
        llm_scores = np.zeros(len(top_k))
        for j, cand_idx in enumerate(top_k):
            movie_id = tc['candidates'][cand_idx]
            
            irl_score = float(irl_norm[j]) if irl_norm is not None and include_irl_in_prompt else None
            prompt = prompt_builder.build_prompt(user_id, movie_id, irl_score)
            
            score = llm_client.score(prompt)
            if score is not None:
                llm_scores[j] = score
            else:
                # Fallback: use IRL score if available, else neutral
                llm_scores[j] = float(irl_norm[j]) * 5 if irl_norm is not None else 3.0
                llm_failures += 1
        
        # Rank among top-K by LLM score (ties broken by IRL reward)
        if irl_rewards is not None:
            # Combine: primary sort by LLM score, secondary by IRL
            sort_key = llm_scores * 1000 + irl_norm  # LLM dominates, IRL breaks ties
        else:
            sort_key = llm_scores
        
        top_k_sorted = top_k[np.argsort(-sort_key)]
        
        # Build full ranking: top-K in LLM order, then remaining 90 in IRL order
        remaining = [idx for idx in range(100) if idx not in top_k]
        full_ranking = list(top_k_sorted) + remaining
        
        # Find rank of positive
        rank = list(full_ranking).index(pos) + 1  # 1-indexed
        rankings.append(rank)
        
        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/{n_samples} — {llm_client.stats()}")
            llm_client.save_cache()  # Periodic save to avoid losing progress
    
    if llm_failures > 0:
        print(f"  LLM failures (fell back to IRL): {llm_failures}")
    
    return rankings


def main():
    print("=" * 60)
    print("  Step 8: LLM Ranker (Architecture C: IRL→LLM)")
    print("=" * 60)
    
    # ── Check API key ──
    if not config.OPENAI_API_KEY:
        print("\n  ERROR: OPENAI_API_KEY not set!")
        print("  Set it in PowerShell:  $env:OPENAI_API_KEY = 'sk-...'")
        print("  Or set it in config.py directly (not recommended for sharing)")
        return
    
    print(f"\n  API key found: {config.OPENAI_API_KEY[:8]}...")
    print(f"  Model: {config.LLM_MODEL}")
    print(f"  Architecture: IRL top-{config.IRL_TOP_K_FOR_LLM} → LLM re-rank")
    
    # ── Load data ──
    print("\n[8.1] Loading data...")
    test_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples_48.pkl"))
    trajectories = load_pickle(os.path.join(config.OUTPUT_DIR, "trajectories.pkl"))
    movie_genres = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_genres.pkl"))
    candidate_pool = load_pickle(os.path.join(config.OUTPUT_DIR, "candidate_pool.pkl"))
    user_similar = load_pickle(os.path.join(config.OUTPUT_DIR, "user_similar.pkl"))
    scaler = load_pickle(os.path.join(config.OUTPUT_DIR, "scaler.pkl"))
    test_df = load_pickle(os.path.join(config.OUTPUT_DIR, "test_df.pkl"))
    
    movies_df = load_movies(config.MOVIES_FILE, config.DATA_FORMAT)
    tags_df = load_tags(config.TAGS_FILE, config.DATA_FORMAT)
    
    # Load Phase 2 IRL-MLP model
    # We need to retrain or load — let's load the scaler from step7
    # Actually, step7 trains inline. Let's use the 48-dim scaler.
    print("\n[8.2] Preparing IRL model...")
    
    # Fit a scaler on 48-dim train data
    train_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples_48.pkl"))
    from step2_build_features import sample_negatives  # for RNG replay
    
    N_train, C, D = train_samples_48['features'].shape
    scaler_48 = StandardScaler()
    scaler_48.fit(train_samples_48['features'].reshape(N_train * C, D))
    
    # Train IRL-MLP on 48-dim (same as step7)
    from step4_irl_reward import MLPRewardModel, prescale_features, train_irl
    
    irl_model = MLPRewardModel(
        feature_dim=config.GRAPHRAG_FEATURE_DIM,
        hidden_dim=config.IRL_HIDDEN_DIM,
        lr=config.IRL_LR
    )
    
    train_scaled = prescale_features(train_samples_48, scaler_48)
    valid_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples_48.pkl"))
    valid_scaled = prescale_features(valid_samples_48, scaler_48)
    
    print("  Training IRL-MLP (48-dim) for pre-filtering...")
    train_irl(
        irl_model, train_scaled, train_samples_48['positive_idx'],
        valid_scaled, valid_samples_48['positive_idx'],
        n_epochs=config.IRL_EPOCHS
    )
    
    # Pre-scale test features
    test_scaled = prescale_features(test_samples_48, scaler_48)
    positive_idx = test_samples_48['positive_idx']
    N_test = test_scaled.shape[0]
    
    # ── IRL pre-filtering ──
    print("\n[8.3] IRL pre-filtering: selecting top-10 candidates...")
    top_k_indices, top_k_rewards, pos_in_top_k = irl_filter_top_k(
        irl_model, test_scaled, positive_idx, k=config.IRL_TOP_K_FOR_LLM
    )
    
    pos_recall = pos_in_top_k.mean()
    print(f"  IRL top-{config.IRL_TOP_K_FOR_LLM} recall: {pos_recall:.4f} "
          f"({pos_in_top_k.sum()}/{N_test} positives retained)")
    
    # ── Reconstruct candidate movie IDs ──
    print("\n[8.4] Reconstructing test candidate movie IDs...")
    test_candidates = reconstruct_test_candidates(test_df, trajectories, candidate_pool)
    print(f"  Reconstructed {len(test_candidates)} test samples")
    
    # ── Cost estimation ──
    n_samples = config.LLM_MAX_SAMPLES if config.LLM_MAX_SAMPLES else N_test
    n_samples = min(n_samples, N_test)
    n_calls = n_samples * config.IRL_TOP_K_FOR_LLM
    est_cost = n_calls * 500 * 0.15 / 1_000_000  # ~500 tokens, $0.15/1M for gpt-4o-mini input
    
    print(f"\n[8.5] Cost estimate:")
    print(f"  Samples: {n_samples}")
    print(f"  LLM calls: {n_calls}")
    print(f"  Estimated cost: ~${est_cost:.2f}")
    print(f"  Estimated time: ~{n_calls * 0.3 / 60:.1f} minutes")
    
    # ── Initialize LLM client + prompt builder ──
    # Use model-specific cache directory so different models don't share cache
    cache_dir = os.path.join(config.OUTPUT_DIR, f"llm_cache_{config.LLM_MODEL.replace('.', '_')}")
    llm_client = LLMClient(model=config.LLM_MODEL, cache_dir=cache_dir)
    prompt_builder = PromptBuilder(movies_df, tags_df, trajectories, movie_genres, user_similar)
    
    if not llm_client.available:
        print("\n  ERROR: LLM client not available. Install: pip install openai")
        return
    
    # ══════════════════════════════════════════════
    # Variant 1: IRL→LLM (Architecture C — our method)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Variant 1: IRL → LLM (Architecture C)")
    print(f"{'='*50}")
    
    irl_llm_rankings = evaluate_llm_ranking(
        test_candidates[:n_samples],
        top_k_indices[:n_samples],
        top_k_rewards[:n_samples],
        positive_idx[:n_samples],
        llm_client, prompt_builder,
        label="IRL→LLM",
        include_irl_in_prompt=True,
    )
    irl_llm_metrics = evaluate_all(irl_llm_rankings, config.EVAL_K_VALUES)
    print_metrics(irl_llm_metrics, "IRL→LLM (Architecture C)")
    
    # Save cache after each variant
    llm_client.save_cache()
    
    # ══════════════════════════════════════════════
    # Variant 2: LLM-only (random top-10, no IRL)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Variant 2: LLM-only (random top-10, no IRL filtering)")
    print(f"{'='*50}")
    
    random_top_k = random_filter_top_k(n_samples, n_candidates=100, 
                                        k=config.IRL_TOP_K_FOR_LLM, seed=99)
    # No IRL rewards for random selection
    random_rewards = np.zeros_like(random_top_k, dtype=float)
    
    llm_only_rankings = evaluate_llm_ranking(
        test_candidates[:n_samples],
        random_top_k,
        None,  # no IRL rewards
        positive_idx[:n_samples],
        llm_client, prompt_builder,
        label="LLM-only",
        include_irl_in_prompt=False,
    )
    llm_only_metrics = evaluate_all(llm_only_rankings, config.EVAL_K_VALUES)
    print_metrics(llm_only_metrics, "LLM-only (random top-10)")
    
    llm_client.save_cache()
    
    # ══════════════════════════════════════════════
    # Variant 3: GraphRAG→LLM (paper's approach — no IRL)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Variant 3: GraphRAG retrieval → LLM (paper's approach)")
    print(f"{'='*50}")
    
    graphrag_top_k, graphrag_scores, graphrag_pos_in_top_k = graphrag_filter_top_k(
        test_samples_48['features'][:n_samples], positive_idx[:n_samples],
        k=config.IRL_TOP_K_FOR_LLM
    )
    graphrag_recall = graphrag_pos_in_top_k.mean()
    print(f"  GraphRAG top-{config.IRL_TOP_K_FOR_LLM} recall: {graphrag_recall:.4f} "
          f"({graphrag_pos_in_top_k.sum()}/{n_samples} positives retained)")
    
    graphrag_llm_rankings = evaluate_llm_ranking(
        test_candidates[:n_samples],
        graphrag_top_k,
        None,  # no IRL rewards for tie-breaking
        positive_idx[:n_samples],
        llm_client, prompt_builder,
        label="GraphRAG→LLM",
        include_irl_in_prompt=False,
    )
    graphrag_llm_metrics = evaluate_all(graphrag_llm_rankings, config.EVAL_K_VALUES)
    print_metrics(graphrag_llm_metrics, "GraphRAG→LLM (paper's approach)")
    
    llm_client.save_cache()
    
    # ══════════════════════════════════════════════
    # Variant 4: IRL-only (from Phase 2, for reference)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Variant 4: IRL-only (MLP, no LLM)")
    print(f"{'='*50}")
    
    irl_only_rankings = rank_with_reward_prescaled(
        irl_model, test_scaled[:n_samples], positive_idx[:n_samples]
    )
    irl_only_metrics = evaluate_all(irl_only_rankings, config.EVAL_K_VALUES)
    print_metrics(irl_only_metrics, "IRL-only (MLP)")
    
    # ══════════════════════════════════════════════
    # Variant 5: GraphRAG-only (no LLM, no IRL — just graph retrieval score)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Variant 5: GraphRAG-only (no LLM, no IRL)")
    print(f"{'='*50}")
    
    # Rank all 100 candidates by GraphRAG score
    graphrag_only_rankings = []
    for i in range(n_samples):
        features_i = test_samples_48['features'][i]  # (100, 48)
        user_ret_sim = features_i[:, 44]
        community_sup = features_i[:, 45]
        shared_concepts = features_i[:, 46]
        community_avg = features_i[:, 47]
        
        def norm(x):
            mn, mx = x.min(), x.max()
            if mx > mn:
                return (x - mn) / (mx - mn)
            return np.zeros_like(x)
        
        score = (0.4 * norm(user_ret_sim) + 0.3 * norm(community_sup) + 
                 0.1 * norm(shared_concepts) + 0.2 * norm(community_avg))
        sorted_idx = np.argsort(-score)
        pos = positive_idx[i]
        rank = np.where(sorted_idx == pos)[0][0] + 1
        graphrag_only_rankings.append(rank)
    
    graphrag_only_metrics = evaluate_all(graphrag_only_rankings, config.EVAL_K_VALUES)
    print_metrics(graphrag_only_metrics, "GraphRAG-only (retrieval score)")
    
    # ══════════════════════════════════════════════
    # Comparison
    # ══════════════════════════════════════════════
    print(f"\n{'='*80}")
    print(f"  PHASE 3: Full LLM Ranker Comparison (n={n_samples})")
    print(f"{'='*80}")
    
    all_results = {
        'LLM-only (rand)': llm_only_metrics,
        'GraphRAG-only': graphrag_only_metrics,
        'GraphRAG→LLM': graphrag_llm_metrics,
        'IRL-only': irl_only_metrics,
        'IRL→LLM': irl_llm_metrics,
    }
    
    metric_names = list(next(iter(all_results.values())).keys())
    col_w = 18
    header = f"{'Metric':<12}" + "".join(f"{name:>{col_w}}" for name in all_results.keys())
    print(header)
    print("-" * len(header))
    
    for metric in metric_names:
        row = f"{metric:<12}"
        values = [all_results[name][metric] for name in all_results]
        best_val = max(values)
        for val in values:
            marker = " *" if val == best_val else "  "
            row += f"{val:>{col_w-2}.4f}{marker}"
        print(row)
    print("=" * len(header))
    print("  (* = best)")
    
    # Recall comparison
    print(f"\n  Top-{config.IRL_TOP_K_FOR_LLM} recall comparison:")
    print(f"    Random:   {10/100:.4f} (expected)")
    print(f"    GraphRAG: {graphrag_recall:.4f} ({graphrag_pos_in_top_k.sum()}/{n_samples})")
    print(f"    IRL:      {pos_recall:.4f} ({pos_in_top_k[:n_samples].sum()}/{n_samples})")
    
    print(f"\n  LLM stats: {llm_client.stats()}")
    
    # ── Save results ──
    print("\n[8.6] Saving results...")
    phase3_results = {
        'irl_only': {'metrics': irl_only_metrics, 'rankings': irl_only_rankings},
        'llm_only': {'metrics': llm_only_metrics, 'rankings': llm_only_rankings},
        'graphrag_only': {'metrics': graphrag_only_metrics, 'rankings': graphrag_only_rankings},
        'graphrag_llm': {'metrics': graphrag_llm_metrics, 'rankings': graphrag_llm_rankings},
        'irl_llm': {'metrics': irl_llm_metrics, 'rankings': irl_llm_rankings},
        'irl_top_k_recall': float(pos_recall),
        'graphrag_top_k_recall': float(graphrag_recall),
        'n_samples': n_samples,
        'model': config.LLM_MODEL,
        'llm_stats': llm_client.stats(),
    }
    save_pickle(phase3_results, os.path.join(config.OUTPUT_DIR, "phase3_results.pkl"))
    save_json({
        'irl_only': irl_only_metrics,
        'llm_only': llm_only_metrics,
        'graphrag_only': graphrag_only_metrics,
        'graphrag_llm': graphrag_llm_metrics,
        'irl_llm': irl_llm_metrics,
        'irl_top_k_recall': float(pos_recall),
        'graphrag_top_k_recall': float(graphrag_recall),
        'n_samples': n_samples,
        'model': config.LLM_MODEL,
    }, os.path.join(config.OUTPUT_DIR, "phase3_metrics.json"))
    
    llm_client.save_cache()
    
    print(f"\n{'='*60}")
    print(f"  Step 8 complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
