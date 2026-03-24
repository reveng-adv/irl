"""
Step 5: Evaluation — Compare All Models Side by Side

Loads results from step 3 (supervised) and step 4 (IRL),
produces comparison tables, and identifies cases where IRL corrected mistakes.
"""

import numpy as np
import os
import config
from utils import load_pickle, load_json, save_json, evaluate_all


def print_comparison_table(all_metrics: dict):
    """Print a formatted comparison table of all models."""
    
    # Collect all metric names
    metric_names = []
    for model_metrics in all_metrics.values():
        for key in model_metrics:
            if key not in metric_names:
                metric_names.append(key)
    
    # Header
    model_names = list(all_metrics.keys())
    col_width = 14
    header = f"{'Metric':<12}" + "".join(f"{name:>{col_width}}" for name in model_names)
    
    print("\n" + "=" * (12 + col_width * len(model_names)))
    print("  Model Comparison")
    print("=" * (12 + col_width * len(model_names)))
    print(header)
    print("-" * (12 + col_width * len(model_names)))
    
    for metric in metric_names:
        row = f"{metric:<12}"
        values = []
        for name in model_names:
            val = all_metrics[name].get(metric, 0)
            values.append(val)
            row += f"{val:>{col_width}.4f}"
        
        # Mark the best
        best_val = max(values)
        print(row)
    
    print("=" * (12 + col_width * len(model_names)))


def analyze_corrections(supervised_rankings, irl_rankings, k=10):
    """
    Analyze cases where IRL corrected the supervised model's mistakes.
    
    Returns stats about:
    - Cases where supervised got it in top-K but IRL didn't
    - Cases where IRL got it in top-K but supervised didn't
    - Cases where both got it / both missed it
    """
    n = len(supervised_rankings)
    
    both_hit = 0
    both_miss = 0
    sup_only = 0
    irl_only = 0
    
    sup_better = []  # indices where supervised ranked better
    irl_better = []  # indices where IRL ranked better
    
    for i in range(n):
        s_hit = supervised_rankings[i] <= k
        i_hit = irl_rankings[i] <= k
        
        if s_hit and i_hit:
            both_hit += 1
        elif s_hit and not i_hit:
            sup_only += 1
        elif not s_hit and i_hit:
            irl_only += 1
        else:
            both_miss += 1
        
        if supervised_rankings[i] < irl_rankings[i]:
            sup_better.append(i)
        elif irl_rankings[i] < supervised_rankings[i]:
            irl_better.append(i)
    
    return {
        'both_hit': both_hit,
        'both_miss': both_miss,
        'supervised_only': sup_only,
        'irl_only': irl_only,
        'total': n,
        'n_irl_better': len(irl_better),
        'n_sup_better': len(sup_better),
        'n_tied': n - len(irl_better) - len(sup_better),
    }


def main():
    print("=" * 60)
    print("  Step 5: Evaluation Comparison")
    print("=" * 60)
    
    # Load results
    print("\n[5.1] Loading results...")
    
    sup_results = load_pickle(os.path.join(config.OUTPUT_DIR, "supervised_results.pkl"))
    irl_results = load_pickle(os.path.join(config.OUTPUT_DIR, "irl_results.pkl"))
    
    # ──────────────────────────────────────────
    # Comparison table
    # ──────────────────────────────────────────
    print("\n[5.2] Test set comparison...")
    
    all_metrics = {
        'Random': evaluate_all(
            list(np.random.RandomState(config.RANDOM_SEED).randint(1, 101, 
                 size=len(sup_results['test_rankings']))),
            config.EVAL_K_VALUES
        ),
        'Popularity': sup_results['popularity_metrics'],
        'Supervised': sup_results['test_metrics'],
        'IRL-Linear': irl_results['linear_test_metrics'],
        'IRL-MLP': irl_results['mlp_test_metrics'],
    }
    
    print_comparison_table(all_metrics)
    
    # ──────────────────────────────────────────
    # Correction analysis: IRL-Linear vs Supervised
    # ──────────────────────────────────────────
    print("\n[5.3] Correction analysis: IRL-Linear vs Supervised (@ top-10)...")
    corrections_linear = analyze_corrections(
        sup_results['test_rankings'],
        irl_results['linear_test_rankings'],
        k=10
    )
    
    print(f"  Both hit top-10:         {corrections_linear['both_hit']}")
    print(f"  Both missed:             {corrections_linear['both_miss']}")
    print(f"  Supervised hit, IRL not: {corrections_linear['supervised_only']}")
    print(f"  IRL hit, Supervised not: {corrections_linear['irl_only']}")
    print(f"  IRL ranked better:       {corrections_linear['n_irl_better']}")
    print(f"  Supervised ranked better:{corrections_linear['n_sup_better']}")
    print(f"  Tied:                    {corrections_linear['n_tied']}")
    
    # ──────────────────────────────────────────
    # Correction analysis: IRL-MLP vs Supervised
    # ──────────────────────────────────────────
    print("\n[5.4] Correction analysis: IRL-MLP vs Supervised (@ top-10)...")
    corrections_mlp = analyze_corrections(
        sup_results['test_rankings'],
        irl_results['mlp_test_rankings'],
        k=10
    )
    
    print(f"  Both hit top-10:         {corrections_mlp['both_hit']}")
    print(f"  Both missed:             {corrections_mlp['both_miss']}")
    print(f"  Supervised hit, IRL not: {corrections_mlp['supervised_only']}")
    print(f"  IRL hit, Supervised not: {corrections_mlp['irl_only']}")
    print(f"  IRL ranked better:       {corrections_mlp['n_irl_better']}")
    print(f"  Supervised ranked better:{corrections_mlp['n_sup_better']}")
    print(f"  Tied:                    {corrections_mlp['n_tied']}")
    
    # ──────────────────────────────────────────
    # Ranking distribution analysis
    # ──────────────────────────────────────────
    print("\n[5.5] Rank distribution of positive item...")
    
    for name, rankings in [
        ("Supervised", sup_results['test_rankings']),
        ("IRL-Linear", irl_results['linear_test_rankings']),
        ("IRL-MLP", irl_results['mlp_test_rankings']),
    ]:
        rankings_arr = np.array(rankings)
        print(f"\n  {name}:")
        print(f"    Mean rank:   {rankings_arr.mean():.1f}")
        print(f"    Median rank: {np.median(rankings_arr):.1f}")
        print(f"    Rank=1:      {(rankings_arr == 1).sum()} ({(rankings_arr == 1).mean()*100:.1f}%)")
        print(f"    Rank<=5:     {(rankings_arr <= 5).sum()} ({(rankings_arr <= 5).mean()*100:.1f}%)")
        print(f"    Rank<=10:    {(rankings_arr <= 10).sum()} ({(rankings_arr <= 10).mean()*100:.1f}%)")
        print(f"    Rank<=20:    {(rankings_arr <= 20).sum()} ({(rankings_arr <= 20).mean()*100:.1f}%)")
    
    # ──────────────────────────────────────────
    # Save comparison
    # ──────────────────────────────────────────
    print("\n[5.6] Saving comparison...")
    comparison = {
        'metrics': {name: {k: round(v, 4) for k, v in m.items()} 
                    for name, m in all_metrics.items()},
        'corrections_linear_vs_supervised': corrections_linear,
        'corrections_mlp_vs_supervised': corrections_mlp,
    }
    save_json(comparison, os.path.join(config.OUTPUT_DIR, "comparison.json"))
    
    # ──────────────────────────────────────────
    # Verdict
    # ──────────────────────────────────────────
    best_model = max(all_metrics, key=lambda m: all_metrics[m].get('NDCG@10', 0))
    best_ndcg = all_metrics[best_model]['NDCG@10']
    
    print(f"\n{'='*60}")
    print(f"  VERDICT: Best model by NDCG@10 = {best_model} ({best_ndcg:.4f})")
    
    irl_wins = (max(
        all_metrics.get('IRL-Linear', {}).get('NDCG@10', 0),
        all_metrics.get('IRL-MLP', {}).get('NDCG@10', 0)
    ) > all_metrics.get('Supervised', {}).get('NDCG@10', 0))
    
    if irl_wins:
        best_irl = 'IRL-MLP' if all_metrics.get('IRL-MLP', {}).get('NDCG@10', 0) >= all_metrics.get('IRL-Linear', {}).get('NDCG@10', 0) else 'IRL-Linear'
        delta = (all_metrics[best_irl]['NDCG@10'] - 
                 all_metrics['Supervised']['NDCG@10'])
        print(f"  {best_irl} improves over Supervised by {delta:.4f} NDCG@10")
        print(f"  GO/NO-GO: ✓ IRL shows improvement — proceed to Phase 2")
    else:
        print(f"  GO/NO-GO: ✗ IRL does not improve — investigate features/hyperparams")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
