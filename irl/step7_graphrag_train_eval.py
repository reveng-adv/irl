"""
Step 7: Train and Evaluate Models with GraphRAG Features (Phase 2)

Re-trains both supervised and IRL models on the 48-dim feature vectors
(original 44 + 4 GraphRAG features), then produces the full 2×2 comparison:

  {Supervised, IRL} × {Flat (44-dim), GraphRAG (48-dim)}

This is the key experiment: does GraphRAG help, does IRL help, 
and is the combination better than either alone?
"""

import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import config
from utils import load_pickle, save_pickle, save_json, evaluate_all, print_metrics

# Import IRL models from step4
from step4_irl_reward import (
    LinearRewardModel, MLPRewardModel, 
    prescale_features, train_irl, rank_with_reward_prescaled
)


def flatten_for_pointwise(samples: dict):
    """Flatten (N, C, D) into (N*C, D) for pointwise classification."""
    features = samples['features']
    labels = samples['labels']
    N, C, D = features.shape
    return features.reshape(N * C, D), labels.reshape(N * C)


def rank_candidates_supervised(model, scaler, samples: dict) -> list:
    """Rank candidates using supervised model's predicted probabilities."""
    features = samples['features']
    positive_idx = samples['positive_idx']
    N, C, D = features.shape
    rankings = []
    
    for i in range(N):
        X_i = scaler.transform(features[i])
        probs = model.predict_proba(X_i)[:, 1]
        sorted_indices = np.argsort(-probs)
        pos = positive_idx[i]
        rank = np.where(sorted_indices == pos)[0][0] + 1
        rankings.append(rank)
    
    return rankings


def train_and_eval_supervised(train_samples, valid_samples, test_samples, label=""):
    """Train supervised baseline and evaluate."""
    print(f"\n{'─'*50}")
    print(f"  Supervised Ranker {label}")
    print(f"{'─'*50}")
    
    X_train, y_train = flatten_for_pointwise(train_samples)
    print(f"  Train: X={X_train.shape}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(
        C=config.SUPERVISED_REG,
        max_iter=config.SUPERVISED_EPOCHS,
        solver='lbfgs',
        class_weight='balanced',
        random_state=config.RANDOM_SEED,
        verbose=0,
    )
    model.fit(X_train_scaled, y_train)
    
    valid_rankings = rank_candidates_supervised(model, scaler, valid_samples)
    valid_metrics = evaluate_all(valid_rankings, config.EVAL_K_VALUES)
    
    test_rankings = rank_candidates_supervised(model, scaler, test_samples)
    test_metrics = evaluate_all(test_rankings, config.EVAL_K_VALUES)
    
    print_metrics(test_metrics, f"Supervised {label} (Test)")
    
    return {
        'model': model, 'scaler': scaler,
        'valid_metrics': valid_metrics, 'valid_rankings': valid_rankings,
        'test_metrics': test_metrics, 'test_rankings': test_rankings,
    }


def train_and_eval_irl(train_samples, valid_samples, test_samples, 
                       feature_dim, scaler, label="", use_mlp=True):
    """Train IRL reward model and evaluate."""
    print(f"\n{'─'*50}")
    print(f"  IRL Reward Model {label}")
    print(f"{'─'*50}")
    
    # Pre-scale
    train_scaled = prescale_features(train_samples, scaler)
    valid_scaled = prescale_features(valid_samples, scaler)
    test_scaled = prescale_features(test_samples, scaler)
    
    if use_mlp:
        model = MLPRewardModel(
            feature_dim=feature_dim,
            hidden_dim=config.IRL_HIDDEN_DIM,
            lr=config.IRL_LR
        )
    else:
        model = LinearRewardModel(
            feature_dim=feature_dim,
            lr=config.IRL_LR
        )
    
    log = train_irl(
        model, train_scaled, train_samples['positive_idx'],
        valid_scaled, valid_samples['positive_idx'],
        n_epochs=config.IRL_EPOCHS
    )
    
    test_rankings = rank_with_reward_prescaled(model, test_scaled, test_samples['positive_idx'])
    test_metrics = evaluate_all(test_rankings, config.EVAL_K_VALUES)
    
    valid_rankings = rank_with_reward_prescaled(model, valid_scaled, valid_samples['positive_idx'])
    valid_metrics = evaluate_all(valid_rankings, config.EVAL_K_VALUES)
    
    print_metrics(test_metrics, f"IRL {label} (Test)")
    
    return {
        'model': model, 'log': log,
        'valid_metrics': valid_metrics, 'valid_rankings': valid_rankings,
        'test_metrics': test_metrics, 'test_rankings': test_rankings,
    }


def main():
    print("=" * 60)
    print("  Step 7: Phase 2 — GraphRAG + IRL Training & Evaluation")
    print("=" * 60)
    
    # Load Phase 0 (44-dim) samples
    print("\n[7.1] Loading Phase 0 (flat 44-dim) samples...")
    train_44 = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples.pkl"))
    valid_44 = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples.pkl"))
    test_44 = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples.pkl"))
    print(f"  44-dim: train={train_44['features'].shape}, "
          f"valid={valid_44['features'].shape}, test={test_44['features'].shape}")
    
    # Load Phase 2 (48-dim) samples
    print("\n[7.2] Loading Phase 2 (GraphRAG 48-dim) samples...")
    train_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples_48.pkl"))
    valid_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples_48.pkl"))
    test_48 = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples_48.pkl"))
    print(f"  48-dim: train={train_48['features'].shape}, "
          f"valid={valid_48['features'].shape}, test={test_48['features'].shape}")
    
    # ══════════════════════════════════════════════
    # Train 4 models: 2×2 ablation
    # ══════════════════════════════════════════════
    
    # 1. Supervised + Flat (already done in step3, but retrain for clean comparison)
    sup_flat = train_and_eval_supervised(train_44, valid_44, test_44, label="(Flat 44-dim)")
    
    # 2. Supervised + GraphRAG
    sup_graph = train_and_eval_supervised(train_48, valid_48, test_48, label="(GraphRAG 48-dim)")
    
    # 3. IRL-MLP + Flat (already done in step4, but retrain for consistency)
    irl_flat = train_and_eval_irl(
        train_44, valid_44, test_44,
        feature_dim=config.FEATURE_DIM,
        scaler=sup_flat['scaler'],
        label="MLP (Flat 44-dim)",
        use_mlp=True
    )
    
    # 4. IRL-MLP + GraphRAG
    irl_graph = train_and_eval_irl(
        train_48, valid_48, test_48,
        feature_dim=config.GRAPHRAG_FEATURE_DIM,
        scaler=sup_graph['scaler'],
        label="MLP (GraphRAG 48-dim)",
        use_mlp=True
    )
    
    # ══════════════════════════════════════════════
    # Comparison table
    # ══════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("  PHASE 2: Full 2×2 Ablation Results (Test Set)")
    print("=" * 80)
    
    all_results = {
        'Supervised (Flat)': sup_flat['test_metrics'],
        'Supervised (GraphRAG)': sup_graph['test_metrics'],
        'IRL-MLP (Flat)': irl_flat['test_metrics'],
        'IRL-MLP (GraphRAG)': irl_graph['test_metrics'],
    }
    
    # Print table
    metric_names = list(next(iter(all_results.values())).keys())
    col_w = 20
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
    
    # ══════════════════════════════════════════════
    # Ablation analysis
    # ══════════════════════════════════════════════
    print("\n[7.3] Ablation analysis (NDCG@10)...")
    
    n10 = 'NDCG@10'
    sup_flat_n = sup_flat['test_metrics'][n10]
    sup_graph_n = sup_graph['test_metrics'][n10]
    irl_flat_n = irl_flat['test_metrics'][n10]
    irl_graph_n = irl_graph['test_metrics'][n10]
    
    print(f"\n  Effect of GraphRAG features:")
    print(f"    Supervised: {sup_flat_n:.4f} → {sup_graph_n:.4f} (Δ={sup_graph_n-sup_flat_n:+.4f})")
    print(f"    IRL-MLP:    {irl_flat_n:.4f} → {irl_graph_n:.4f} (Δ={irl_graph_n-irl_flat_n:+.4f})")
    
    print(f"\n  Effect of IRL (vs Supervised):")
    print(f"    Flat:     {sup_flat_n:.4f} → {irl_flat_n:.4f} (Δ={irl_flat_n-sup_flat_n:+.4f})")
    print(f"    GraphRAG: {sup_graph_n:.4f} → {irl_graph_n:.4f} (Δ={irl_graph_n-sup_graph_n:+.4f})")
    
    print(f"\n  Combined improvement (Sup-Flat → IRL-GraphRAG):")
    print(f"    {sup_flat_n:.4f} → {irl_graph_n:.4f} (Δ={irl_graph_n-sup_flat_n:+.4f})")
    
    # ══════════════════════════════════════════════
    # Same analysis for HR@10
    # ══════════════════════════════════════════════
    h10 = 'HR@10'
    print(f"\n  Same analysis for HR@10:")
    print(f"    Sup-Flat:     {sup_flat['test_metrics'][h10]:.4f}")
    print(f"    Sup-GraphRAG: {sup_graph['test_metrics'][h10]:.4f}")
    print(f"    IRL-Flat:     {irl_flat['test_metrics'][h10]:.4f}")
    print(f"    IRL-GraphRAG: {irl_graph['test_metrics'][h10]:.4f}")
    
    # ══════════════════════════════════════════════
    # Save everything
    # ══════════════════════════════════════════════
    print("\n[7.4] Saving Phase 2 results...")
    
    phase2_results = {
        'sup_flat': {'test': sup_flat['test_metrics'], 'valid': sup_flat['valid_metrics'],
                     'rankings': sup_flat['test_rankings']},
        'sup_graph': {'test': sup_graph['test_metrics'], 'valid': sup_graph['valid_metrics'],
                      'rankings': sup_graph['test_rankings']},
        'irl_flat': {'test': irl_flat['test_metrics'], 'valid': irl_flat['valid_metrics'],
                     'rankings': irl_flat['test_rankings']},
        'irl_graph': {'test': irl_graph['test_metrics'], 'valid': irl_graph['valid_metrics'],
                      'rankings': irl_graph['test_rankings']},
    }
    save_pickle(phase2_results, os.path.join(config.OUTPUT_DIR, "phase2_results.pkl"))
    
    # JSON-friendly version
    phase2_json = {
        name: {k: v for k, v in data.items() if k != 'rankings'}
        for name, data in phase2_results.items()
    }
    save_json(phase2_json, os.path.join(config.OUTPUT_DIR, "phase2_metrics.json"))
    
    # ══════════════════════════════════════════════
    # Verdict
    # ══════════════════════════════════════════════
    best_model = max(all_results, key=lambda m: all_results[m][n10])
    best_ndcg = all_results[best_model][n10]
    
    print(f"\n{'='*60}")
    print(f"  VERDICT: Best model = {best_model}")
    print(f"           NDCG@10 = {best_ndcg:.4f}")
    
    if 'GraphRAG' in best_model and 'IRL' in best_model:
        print(f"  ✓ IRL + GraphRAG is the winning combination!")
        print(f"    Improvement over Supervised-Flat: "
              f"+{best_ndcg - sup_flat_n:.4f} NDCG@10")
    elif 'GraphRAG' in best_model:
        print(f"  → GraphRAG helps but IRL doesn't add value on top")
    elif 'IRL' in best_model:
        print(f"  → IRL helps but GraphRAG doesn't add value on top")
    else:
        print(f"  ✗ Neither GraphRAG nor IRL improves — investigate")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
