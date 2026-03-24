"""
Step 3: Supervised Ranking Baseline

Trains a pointwise binary classifier: for each (state, action) feature vector,
predict whether it's the positive candidate or a negative.
At test time, rank candidates by predicted probability.

This is the "no IRL" baseline — same features, but no listwise/IRL formulation.
"""

import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import config
from utils import load_pickle, save_pickle, save_json, evaluate_all, print_metrics


def flatten_for_pointwise(samples: dict):
    """
    Flatten (n_samples, n_candidates, n_features) into pointwise format
    for binary classification.
    
    Returns:
        X: (n_samples * n_candidates, n_features)
        y: (n_samples * n_candidates,)
    """
    features = samples['features']       # (N, 100, 44)
    labels = samples['labels']           # (N, 100)
    
    N, C, D = features.shape
    X = features.reshape(N * C, D)
    y = labels.reshape(N * C)
    
    return X, y


def rank_candidates(model, scaler, samples: dict) -> list:
    """
    Rank candidates using model's predicted probabilities.
    
    Returns:
        List of ranks (1-indexed) of the positive item for each sample.
    """
    features = samples['features']       # (N, 100, 44)
    positive_idx = samples['positive_idx']  # (N,)
    
    N, C, D = features.shape
    rankings = []
    
    for i in range(N):
        X_i = scaler.transform(features[i])  # (100, 44)
        
        # Get probability of being positive
        probs = model.predict_proba(X_i)[:, 1]  # (100,)
        
        # Rank: argsort descending, find where positive is
        sorted_indices = np.argsort(-probs)
        pos = positive_idx[i]
        rank = np.where(sorted_indices == pos)[0][0] + 1  # 1-indexed
        rankings.append(rank)
    
    return rankings


def main():
    print("=" * 60)
    print("  Step 3: Supervised Ranking Baseline")
    print("=" * 60)
    
    # Load feature matrices
    print("\n[3.1] Loading feature matrices...")
    train_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples.pkl"))
    valid_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples.pkl"))
    test_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples.pkl"))
    
    print(f"  Train: {train_samples['features'].shape}")
    print(f"  Valid: {valid_samples['features'].shape}")
    print(f"  Test:  {test_samples['features'].shape}")
    
    # Flatten train data for pointwise classification
    print("\n[3.2] Preparing training data...")
    X_train, y_train = flatten_for_pointwise(train_samples)
    print(f"  Flattened: X={X_train.shape}, y={y_train.shape}")
    print(f"  Positive rate: {y_train.mean():.4f} (should be ~0.01 for 1/100)")
    
    # Scale features
    print("\n[3.3] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train logistic regression
    print("\n[3.4] Training logistic regression...")
    model = LogisticRegression(
        C=config.SUPERVISED_REG,
        max_iter=config.SUPERVISED_EPOCHS,
        solver='lbfgs',
        class_weight='balanced',  # Handle class imbalance (1:99)
        random_state=config.RANDOM_SEED,
        verbose=1,
    )
    model.fit(X_train_scaled, y_train)
    
    train_acc = model.score(X_train_scaled, y_train)
    print(f"  Train accuracy: {train_acc:.4f}")
    
    # Evaluate on validation set
    print("\n[3.5] Evaluating on validation set...")
    valid_rankings = rank_candidates(model, scaler, valid_samples)
    valid_metrics = evaluate_all(valid_rankings, config.EVAL_K_VALUES)
    print_metrics(valid_metrics, "Supervised Baseline (Valid)")
    
    # Evaluate on test set
    print("\n[3.6] Evaluating on test set...")
    test_rankings = rank_candidates(model, scaler, test_samples)
    test_metrics = evaluate_all(test_rankings, config.EVAL_K_VALUES)
    print_metrics(test_metrics, "Supervised Baseline (Test)")
    
    # Popularity baseline comparison
    print("\n[3.7] Popularity baseline (rank by movie popularity only)...")
    pop_rankings_test = rank_by_popularity(test_samples)
    pop_metrics = evaluate_all(pop_rankings_test, config.EVAL_K_VALUES)
    print_metrics(pop_metrics, "Popularity Baseline (Test)")
    
    # Random baseline
    print("\n[3.8] Random baseline...")
    rng = np.random.RandomState(config.RANDOM_SEED)
    random_rankings = [rng.randint(1, 101) for _ in range(len(test_rankings))]
    random_metrics = evaluate_all(random_rankings, config.EVAL_K_VALUES)
    print_metrics(random_metrics, "Random Baseline (Test)")
    
    # Save results
    print("\n[3.9] Saving results...")
    results = {
        'valid_metrics': valid_metrics,
        'test_metrics': test_metrics,
        'popularity_metrics': pop_metrics,
        'random_metrics': random_metrics,
        'valid_rankings': valid_rankings,
        'test_rankings': test_rankings,
    }
    save_pickle(results, os.path.join(config.OUTPUT_DIR, "supervised_results.pkl"))
    save_json({
        'valid': valid_metrics,
        'test': test_metrics,
        'popularity': pop_metrics,
        'random': random_metrics,
    }, os.path.join(config.OUTPUT_DIR, "supervised_metrics.json"))
    
    # Save model
    save_pickle(model, os.path.join(config.OUTPUT_DIR, "supervised_model.pkl"))
    save_pickle(scaler, os.path.join(config.OUTPUT_DIR, "scaler.pkl"))
    
    print("\n" + "=" * 60)
    print("  Step 3 complete.")
    print("=" * 60)


def rank_by_popularity(samples: dict) -> list:
    """Simple baseline: rank candidates by their popularity feature."""
    features = samples['features']
    positive_idx = samples['positive_idx']
    
    N, C, D = features.shape
    rankings = []
    
    # Popularity is the last feature in action_features block
    # Action features are at indices [NUM_GENRES+2 : 2*NUM_GENRES+3]
    # Popularity is at index 2*NUM_GENRES + 2 (= 42)
    pop_feature_idx = config.NUM_GENRES * 2 + 2
    
    for i in range(N):
        pops = features[i, :, pop_feature_idx]  # (100,)
        sorted_indices = np.argsort(-pops)
        pos = positive_idx[i]
        rank = np.where(sorted_indices == pos)[0][0] + 1
        rankings.append(rank)
    
    return rankings


if __name__ == "__main__":
    main()
