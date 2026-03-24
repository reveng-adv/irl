"""
Step 9: Improved LLM Ranker — Fixed scoring via listwise ranking prompt

Improvements over step8:
  1. Fix 2B: Ask LLM to rank all candidates at once (no tied 1-5 scores)
  2. Fix 3B: Expand to top-20 candidates (higher recall ceiling)
  3. Fix 4:  Learned α combination: final = α·LLM_rank + (1-α)·IRL_rank
             Tuned on validation set

Pipeline:
  1. IRL selects top-20 from 100 candidates
  2. ONE LLM call per sample: "Rank these 20 movies for this user"
  3. LLM returns ordered ranking (no ties)
  4. Combine LLM rank + IRL rank with tuned α
  5. Evaluate and compare against step8 results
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
    load_pickle, save_pickle, save_json,
    evaluate_all, print_metrics, load_movies, load_tags
)
from step4_irl_reward import MLPRewardModel, prescale_features, rank_with_reward_prescaled
from step8_llm_ranker import (
    LLMClient, PromptBuilder, irl_filter_top_k, 
    reconstruct_test_candidates
)
from sklearn.preprocessing import StandardScaler


# ══════════════════════════════════════════════
# Listwise Ranking Prompt
# ══════════════════════════════════════════════

class ListwisePromptBuilder:
    """Builds a single prompt that asks the LLM to rank all candidates at once."""
    
    def __init__(self, movies_df, tags_df, trajectories, movie_genres, user_similar):
        self.prompt_builder = PromptBuilder(
            movies_df, tags_df, trajectories, movie_genres, user_similar
        )
        self.movies_df = movies_df.set_index('movieId') if 'movieId' in movies_df.columns else movies_df
        self.movie_tags = self.prompt_builder.movie_tags
    
    def build_listwise_prompt(self, user_id: int, candidate_movie_ids: List[int]) -> str:
        """
        Build a single prompt asking the LLM to rank all candidates.
        
        Returns a prompt like:
          USER PROFILE: ...
          
          CANDIDATE MOVIES:
          1. The Silence of the Lambs (1991) — Crime, Horror, Thriller [psychological, serial killer]
          2. Forrest Gump (1994) — Comedy, Drama, Romance, War
          ...
          
          Rank these movies from most to least likely for this user to enjoy.
          Answer with ONLY the numbers in order, e.g.: 3, 7, 1, 5, ...
        """
        profile = self.prompt_builder._get_user_profile(user_id)
        
        parts = []
        
        # User profile
        parts.append("USER PROFILE:")
        if profile['genres']:
            genre_str = ", ".join(f"{g} ({p}%)" for g, p in profile['genres'].items())
            parts.append(f"  Preferred genres: {genre_str}")
        parts.append(f"  Total movies rated positively: {profile['count']}")
        if profile['recent']:
            parts.append(f"  Recently enjoyed: {', '.join(profile['recent'])}")
        
        # Community context (summarized)
        community_hits = 0
        for mid in candidate_movie_ids:
            ctx = self.prompt_builder._get_community_context(user_id, mid)
            if ctx:
                community_hits += 1
        if community_hits > 0:
            parts.append(f"\nCOMMUNITY: {community_hits} of these {len(candidate_movie_ids)} movies were enjoyed by similar users.")
        
        # Candidate movies
        parts.append(f"\nCANDIDATE MOVIES:")
        for i, mid in enumerate(candidate_movie_ids, 1):
            movie_info = self.prompt_builder._get_movie_info(mid)
            line = f"  {i}. {movie_info['title']} — {movie_info['genres']}"
            if movie_info['tags']:
                line += f" [{', '.join(movie_info['tags'][:3])}]"
            
            # Add per-movie community note
            ctx = self.prompt_builder._get_community_context(user_id, mid)
            if ctx:
                line += f" (liked by similar users)"
            
            parts.append(line)
        
        parts.append(f"\nRank these {len(candidate_movie_ids)} movies from most to least "
                     f"likely for this user to enjoy.")
        parts.append("Answer with ONLY the numbers in order, separated by commas.")
        parts.append(f"Example format: 3, 7, 1, 5, ...")
        
        return "\n".join(parts)


def parse_ranking_response(raw: str, n_candidates: int) -> Optional[List[int]]:
    """
    Parse LLM ranking response into ordered list of 1-indexed positions.
    
    Expected: "3, 7, 1, 5, 2, 10, 4, 8, 6, 9"
    Returns: [3, 7, 1, 5, 2, 10, 4, 8, 6, 9] (1-indexed)
    
    Returns None if parsing fails.
    """
    # Extract all numbers
    numbers = re.findall(r'\d+', raw)
    numbers = [int(n) for n in numbers if 1 <= int(n) <= n_candidates]
    
    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for n in numbers:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    
    if len(unique) < 3:
        return None  # Too few valid rankings
    
    # If not all candidates are ranked, append missing ones at the end
    all_positions = set(range(1, n_candidates + 1))
    missing = sorted(all_positions - seen)
    unique.extend(missing)
    
    return unique[:n_candidates]


class ListwiseLLMClient:
    """LLM client specialized for listwise ranking prompts."""
    
    def __init__(self, model: str, cache_dir: str):
        self.model = model
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        self.cache_file = os.path.join(cache_dir, "listwise_cache.json")
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'r') as f:
                self.cache = json.load(f)
            print(f"  Loaded listwise cache: {len(self.cache)} entries")
        else:
            self.cache = {}
        
        self.api_calls = 0
        self.cache_hits = 0
        self.parse_failures = 0
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
            self.available = True
        except Exception as e:
            print(f"  WARNING: OpenAI client init failed: {e}")
            self.available = False
    
    def rank(self, prompt: str, n_candidates: int) -> Optional[List[int]]:
        """
        Send ranking prompt to LLM, return parsed ranking (1-indexed).
        """
        key = hashlib.md5(prompt.encode()).hexdigest()
        
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        
        if not self.available:
            return None
        
        for attempt in range(config.LLM_MAX_RETRIES):
            try:
                token_param = {}
                if '5' in self.model or '4.1' in self.model:
                    token_param['max_completion_tokens'] = 200
                else:
                    token_param['max_tokens'] = 200
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": (
                            "You are a movie recommendation system. "
                            "Given a user profile and a list of candidate movies, "
                            "rank them from most to least likely for the user to enjoy. "
                            "Answer with ONLY the movie numbers in order, separated by commas. "
                            "No explanations."
                        )},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=config.LLM_TEMPERATURE,
                    **token_param,
                    timeout=60,
                )
                
                raw = response.choices[0].message.content.strip()
                ranking = parse_ranking_response(raw, n_candidates)
                
                if ranking is not None:
                    self.cache[key] = ranking
                    self.api_calls += 1
                    time.sleep(config.LLM_RATE_LIMIT_DELAY)
                    return ranking
                else:
                    self.parse_failures += 1
                
            except Exception as e:
                if attempt < config.LLM_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f"    API failed after {config.LLM_MAX_RETRIES} retries: {e}")
        
        return None
    
    def save_cache(self):
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f)
    
    def stats(self) -> str:
        return (f"API calls: {self.api_calls}, Cache hits: {self.cache_hits}, "
                f"Parse failures: {self.parse_failures}, Cache size: {len(self.cache)}")


# ══════════════════════════════════════════════
# Alpha tuning
# ══════════════════════════════════════════════

def combine_rankings(irl_ranks, llm_ranks, alpha):
    """
    Combine IRL rank and LLM rank with weight alpha.
    
    final_score = alpha * llm_rank + (1 - alpha) * irl_rank
    LOWER is better (rank 1 = best).
    
    Args:
        irl_ranks: array of IRL ranks (1-indexed) for each candidate in top-K
        llm_ranks: array of LLM ranks (1-indexed) for each candidate in top-K
        alpha: weight for LLM (0 = IRL only, 1 = LLM only)
    
    Returns:
        combined ranks (re-ranked indices, 0-indexed into top-K)
    """
    combined = alpha * llm_ranks + (1 - alpha) * irl_ranks
    return np.argsort(combined)  # lowest combined rank first


def evaluate_with_alpha(
    test_candidates, top_k_indices, top_k_irl_ranks, top_k_llm_ranks,
    positive_idx, alpha, n_samples
):
    """Evaluate a specific alpha value. Returns rankings list."""
    rankings = []
    
    for i in range(n_samples):
        pos = positive_idx[i]
        top_k = top_k_indices[i]
        
        # Combine IRL + LLM ranks
        combined_order = combine_rankings(
            top_k_irl_ranks[i], top_k_llm_ranks[i], alpha
        )
        top_k_reranked = top_k[combined_order]
        
        # Full ranking: reranked top-K, then remaining 90
        remaining = [idx for idx in range(100) if idx not in top_k]
        full_ranking = list(top_k_reranked) + remaining
        
        rank = full_ranking.index(pos) + 1
        rankings.append(rank)
    
    return rankings


def tune_alpha(
    valid_candidates, valid_top_k_indices, valid_top_k_irl_ranks, valid_top_k_llm_ranks,
    valid_positive_idx, n_samples
):
    """
    Tune alpha on validation set by grid search.
    Returns best alpha and results for all alphas.
    """
    alphas = np.arange(0.0, 1.05, 0.1)
    results = {}
    
    for alpha in alphas:
        alpha = round(alpha, 1)
        rankings = evaluate_with_alpha(
            valid_candidates, valid_top_k_indices, valid_top_k_irl_ranks,
            valid_top_k_llm_ranks, valid_positive_idx, alpha, n_samples
        )
        metrics = evaluate_all(rankings, config.EVAL_K_VALUES)
        results[alpha] = metrics
        print(f"    α={alpha:.1f}: NDCG@10={metrics['NDCG@10']:.4f}, "
              f"HR@10={metrics['HR@10']:.4f}, MRR={metrics['MRR']:.4f}")
    
    best_alpha = max(results, key=lambda a: results[a]['NDCG@10'])
    return best_alpha, results


# ══════════════════════════════════════════════
# Reconstruct validation candidates (same as test but for valid set)
# ══════════════════════════════════════════════

def reconstruct_valid_candidates(valid_df, trajectories, candidate_pool):
    """Re-derive candidate movie IDs for validation samples."""
    from step2_build_features import sample_negatives
    
    rng = np.random.RandomState(config.RANDOM_SEED)
    n_candidates = config.NUM_NEGATIVE_CANDIDATES + 1
    
    # Advance through train samples
    for user_id, traj in trajectories.items():
        if len(traj) < 2:
            continue
        for t in range(1, len(traj)):
            history_set = set(m for m, ts, r in traj[:t])
            target = traj[t][0]
            sample_negatives(target, history_set, candidate_pool,
                           config.NUM_NEGATIVE_CANDIDATES, rng)
            rng.randint(0, n_candidates)
    
    # NOW at valid RNG state
    valid_candidates = []
    for _, row in valid_df.iterrows():
        user_id = row['userId']
        target_movie = row['movieId']
        traj = trajectories.get(user_id, [])
        history_set = set(m for m, ts, r in traj)
        
        negatives = sample_negatives(target_movie, history_set, candidate_pool,
                                     config.NUM_NEGATIVE_CANDIDATES, rng)
        candidates = negatives.copy()
        pos_idx = rng.randint(0, n_candidates)
        candidates.insert(pos_idx, target_movie)
        
        valid_candidates.append({
            'user_id': user_id,
            'target_movie': target_movie,
            'pos_idx': pos_idx,
            'candidates': candidates,
        })
    
    return valid_candidates


# ══════════════════════════════════════════════
# Run listwise LLM ranking on a set of samples
# ══════════════════════════════════════════════

def run_listwise_ranking(
    candidates_list, top_k_indices, positive_idx,
    llm_client, prompt_builder, n_samples, split_name="test"
):
    """
    Run listwise LLM ranking. Returns:
        top_k_llm_ranks: (N, K) — LLM's rank for each candidate in top-K (1-indexed)
        top_k_irl_ranks: (N, K) — IRL's rank within top-K (1=best, K=worst)
    """
    K = top_k_indices.shape[1]
    top_k_llm_ranks = np.full((n_samples, K), K, dtype=float)  # default: last
    top_k_irl_ranks = np.zeros((n_samples, K), dtype=float)
    
    print(f"\n  Running listwise LLM ranking on {split_name} ({n_samples} samples, 1 call each)...")
    
    for i in range(n_samples):
        tc = candidates_list[i]
        user_id = tc['user_id']
        top_k = top_k_indices[i]
        
        # IRL rank within top-K (1=best IRL pick, K=worst)
        top_k_irl_ranks[i] = np.arange(1, K + 1, dtype=float)
        
        # Get movie IDs for top-K candidates
        movie_ids = [tc['candidates'][idx] for idx in top_k]
        
        # Build listwise prompt
        prompt = prompt_builder.build_listwise_prompt(user_id, movie_ids)
        
        # Call LLM
        ranking = llm_client.rank(prompt, K)
        
        if ranking is not None:
            # ranking is 1-indexed positions in the prompt order
            # Convert to LLM rank for each position in top_k
            for llm_rank_pos, prompt_pos in enumerate(ranking):
                if prompt_pos - 1 < K:  # 1-indexed to 0-indexed
                    top_k_llm_ranks[i, prompt_pos - 1] = llm_rank_pos + 1
        else:
            # Fallback: use IRL order
            top_k_llm_ranks[i] = top_k_irl_ranks[i]
        
        if (i + 1) % 50 == 0:
            print(f"    {split_name} {i+1}/{n_samples} — {llm_client.stats()}")
            llm_client.save_cache()
    
    llm_client.save_cache()
    return top_k_irl_ranks, top_k_llm_ranks


# ══════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════

TOP_K = 20  # Expand from 10 to 20

def main():
    print("=" * 60)
    print("  Step 9: Improved LLM Ranker (Listwise + α-tuning)")
    print("=" * 60)
    
    if not config.OPENAI_API_KEY:
        print("\n  ERROR: OPENAI_API_KEY not set!")
        return
    
    print(f"\n  Model: {config.LLM_MODEL}")
    print(f"  Top-K: {TOP_K} (expanded from 10)")
    print(f"  Approach: 1 LLM call per sample (listwise ranking)")
    
    # ── Load data ──
    print("\n[9.1] Loading data...")
    test_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples_48.pkl"))
    valid_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples_48.pkl"))
    train_samples_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples_48.pkl"))
    trajectories = load_pickle(os.path.join(config.OUTPUT_DIR, "trajectories.pkl"))
    movie_genres = load_pickle(os.path.join(config.OUTPUT_DIR, "movie_genres.pkl"))
    candidate_pool = load_pickle(os.path.join(config.OUTPUT_DIR, "candidate_pool.pkl"))
    user_similar = load_pickle(os.path.join(config.OUTPUT_DIR, "user_similar.pkl"))
    test_df = load_pickle(os.path.join(config.OUTPUT_DIR, "test_df.pkl"))
    valid_df = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_df.pkl"))
    movies_df = load_movies(config.MOVIES_FILE, config.DATA_FORMAT)
    tags_df = load_tags(config.TAGS_FILE, config.DATA_FORMAT)
    
    # ── Train IRL model ──
    print("\n[9.2] Training IRL-MLP (48-dim)...")
    N_train, C, D = train_samples_48['features'].shape
    scaler_48 = StandardScaler()
    scaler_48.fit(train_samples_48['features'].reshape(N_train * C, D))
    
    from step4_irl_reward import train_irl
    irl_model = MLPRewardModel(
        feature_dim=config.GRAPHRAG_FEATURE_DIM,
        hidden_dim=config.IRL_HIDDEN_DIM,
        lr=config.IRL_LR
    )
    train_scaled = prescale_features(train_samples_48, scaler_48)
    valid_scaled = prescale_features(valid_samples_48, scaler_48)
    train_irl(
        irl_model, train_scaled, train_samples_48['positive_idx'],
        valid_scaled, valid_samples_48['positive_idx'],
        n_epochs=config.IRL_EPOCHS
    )
    
    # ── IRL top-20 filtering ──
    print(f"\n[9.3] IRL top-{TOP_K} filtering...")
    test_scaled = prescale_features(test_samples_48, scaler_48)
    test_pos_idx = test_samples_48['positive_idx']
    N_test = test_scaled.shape[0]
    
    test_top_k, test_top_k_rewards, test_pos_in_top_k = irl_filter_top_k(
        irl_model, test_scaled, test_pos_idx, k=TOP_K
    )
    test_recall = test_pos_in_top_k.mean()
    print(f"  IRL top-{TOP_K} recall (test): {test_recall:.4f} "
          f"({test_pos_in_top_k.sum()}/{N_test})")
    
    valid_top_k, valid_top_k_rewards, valid_pos_in_top_k = irl_filter_top_k(
        irl_model, valid_scaled, valid_samples_48['positive_idx'], k=TOP_K
    )
    valid_recall = valid_pos_in_top_k.mean()
    print(f"  IRL top-{TOP_K} recall (valid): {valid_recall:.4f} "
          f"({valid_pos_in_top_k.sum()}/{len(valid_samples_48['positive_idx'])})")
    
    # ── Reconstruct candidate movie IDs ──
    print("\n[9.4] Reconstructing candidate movie IDs...")
    test_candidates = reconstruct_test_candidates(test_df, trajectories, candidate_pool)
    valid_candidates = reconstruct_valid_candidates(valid_df, trajectories, candidate_pool)
    print(f"  Test: {len(test_candidates)}, Valid: {len(valid_candidates)}")
    
    # ── Cost estimate ──
    n_test = config.LLM_MAX_SAMPLES if config.LLM_MAX_SAMPLES else N_test
    n_test = min(n_test, N_test)
    n_valid = len(valid_candidates)
    total_calls = n_test + n_valid  # 1 call per sample!
    print(f"\n[9.5] Cost estimate:")
    print(f"  Test samples: {n_test}, Valid samples: {n_valid}")
    print(f"  Total LLM calls: {total_calls} (1 per sample, listwise)")
    print(f"  Estimated cost: ~${total_calls * 1000 * 0.15 / 1_000_000:.2f} (gpt-4o-mini)")
    
    # ── Initialize LLM ──
    cache_dir = os.path.join(config.OUTPUT_DIR, f"llm_listwise_{config.LLM_MODEL.replace('.', '_')}")
    llm_client = ListwiseLLMClient(model=config.LLM_MODEL, cache_dir=cache_dir)
    prompt_builder = ListwisePromptBuilder(movies_df, tags_df, trajectories, movie_genres, user_similar)
    
    if not llm_client.available:
        print("\n  ERROR: LLM client not available.")
        return
    
    # ══════════════════════════════════════════════
    # Step A: Run listwise LLM on validation set (for α tuning)
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Step A: Listwise LLM on validation set (α tuning)")
    print(f"{'='*50}")
    
    valid_irl_ranks, valid_llm_ranks = run_listwise_ranking(
        valid_candidates, valid_top_k, valid_samples_48['positive_idx'],
        llm_client, prompt_builder, n_valid, split_name="valid"
    )
    
    # ── Tune α ──
    print(f"\n  Tuning α on validation set...")
    best_alpha, alpha_results = tune_alpha(
        valid_candidates, valid_top_k, valid_irl_ranks, valid_llm_ranks,
        valid_samples_48['positive_idx'], n_valid
    )
    print(f"\n  Best α = {best_alpha:.1f}")
    
    # ══════════════════════════════════════════════
    # Step B: Run listwise LLM on test set
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Step B: Listwise LLM on test set")
    print(f"{'='*50}")
    
    test_irl_ranks, test_llm_ranks = run_listwise_ranking(
        test_candidates[:n_test], test_top_k[:n_test], test_pos_idx[:n_test],
        llm_client, prompt_builder, n_test, split_name="test"
    )
    
    # ══════════════════════════════════════════════
    # Step C: Evaluate with tuned α
    # ══════════════════════════════════════════════
    print(f"\n{'='*50}")
    print(f"  Step C: Evaluation with best α={best_alpha:.1f}")
    print(f"{'='*50}")
    
    # IRL-only (all 100, no top-K restriction)
    irl_only_rankings = rank_with_reward_prescaled(
        irl_model, test_scaled[:n_test], test_pos_idx[:n_test]
    )
    irl_only_metrics = evaluate_all(irl_only_rankings, config.EVAL_K_VALUES)
    print_metrics(irl_only_metrics, "IRL-only (baseline)")
    
    # LLM-only (α=1.0)
    llm_only_rankings = evaluate_with_alpha(
        test_candidates[:n_test], test_top_k[:n_test],
        test_irl_ranks, test_llm_ranks, test_pos_idx[:n_test],
        alpha=1.0, n_samples=n_test
    )
    llm_only_metrics = evaluate_all(llm_only_rankings, config.EVAL_K_VALUES)
    print_metrics(llm_only_metrics, f"LLM-only (α=1.0, top-{TOP_K})")
    
    # IRL+LLM with tuned α
    combined_rankings = evaluate_with_alpha(
        test_candidates[:n_test], test_top_k[:n_test],
        test_irl_ranks, test_llm_ranks, test_pos_idx[:n_test],
        alpha=best_alpha, n_samples=n_test
    )
    combined_metrics = evaluate_all(combined_rankings, config.EVAL_K_VALUES)
    print_metrics(combined_metrics, f"IRL+LLM (α={best_alpha:.1f}, top-{TOP_K})")
    
    # Also show α=0 (pure IRL within top-K)
    irl_topk_rankings = evaluate_with_alpha(
        test_candidates[:n_test], test_top_k[:n_test],
        test_irl_ranks, test_llm_ranks, test_pos_idx[:n_test],
        alpha=0.0, n_samples=n_test
    )
    irl_topk_metrics = evaluate_all(irl_topk_rankings, config.EVAL_K_VALUES)
    
    # ══════════════════════════════════════════════
    # Comparison table
    # ══════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  STEP 9: Improved LLM Ranker Results (n={n_test})")
    print(f"{'='*70}")
    
    all_results = {
        f'IRL-only (all 100)': irl_only_metrics,
        f'IRL top-{TOP_K} (α=0)': irl_topk_metrics,
        f'LLM-only (α=1)': llm_only_metrics,
        f'IRL+LLM (α={best_alpha})': combined_metrics,
    }
    
    metric_names = list(next(iter(all_results.values())).keys())
    col_w = 22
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
    
    print(f"\n  IRL top-{TOP_K} recall: {test_recall:.4f}")
    print(f"  Best α (tuned on valid): {best_alpha:.1f}")
    print(f"  LLM stats: {llm_client.stats()}")
    
    # ── α sensitivity ──
    print(f"\n  α sensitivity (validation set, NDCG@10):")
    for alpha, metrics in sorted(alpha_results.items()):
        bar = "#" * int(metrics['NDCG@10'] * 100)
        marker = " ← best" if alpha == best_alpha else ""
        print(f"    α={alpha:.1f}: {metrics['NDCG@10']:.4f} {bar}{marker}")
    
    # ── Save ──
    print(f"\n[9.6] Saving results...")
    step9_results = {
        'irl_only': irl_only_metrics,
        'irl_topk': irl_topk_metrics,
        'llm_only': llm_only_metrics,
        'combined': combined_metrics,
        'best_alpha': best_alpha,
        'alpha_results': {str(k): v for k, v in alpha_results.items()},
        'irl_top_k_recall': float(test_recall),
        'top_k': TOP_K,
        'n_samples': n_test,
        'model': config.LLM_MODEL,
    }
    save_json(step9_results, os.path.join(config.OUTPUT_DIR, "step9_metrics.json"))
    save_pickle(step9_results, os.path.join(config.OUTPUT_DIR, "step9_results.pkl"))
    
    # ── Verdict ──
    combined_better = combined_metrics['NDCG@10'] > irl_only_metrics['NDCG@10']
    delta = combined_metrics['NDCG@10'] - irl_only_metrics['NDCG@10']
    
    print(f"\n{'='*60}")
    if combined_better:
        print(f"  ✓ IRL+LLM (α={best_alpha}) BEATS IRL-only by +{delta:.4f} NDCG@10!")
    else:
        print(f"  ✗ IRL+LLM (α={best_alpha}) does not beat IRL-only (Δ={delta:+.4f} NDCG@10)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
