"""
Step 4: IRL Reward Model Training

Learns a reward function R(s, a) from expert trajectories using the
softmax policy formulation (equivalent to MaxEntropy IRL in single-step):

    π(a | s) = exp(R(s,a)) / Σ_a' exp(R(s,a'))

Training loss = negative log-likelihood of expert actions:
    
    L = -Σ_t log π(a_t* | s_t)

This is listwise learning — the model sees all 100 candidates at once
and learns to assign highest reward to the expert's actual choice.

Supports both linear and MLP reward models.
"""

import numpy as np
import os
import config
from utils import load_pickle, save_pickle, save_json, evaluate_all, print_metrics
from sklearn.preprocessing import StandardScaler


# ──────────────────────────────────────────────
# Linear Reward Model (no PyTorch needed)
# ──────────────────────────────────────────────

class LinearRewardModel:
    """
    Linear reward: R(s, a) = w · φ(s, a) + b
    Trained with softmax cross-entropy (listwise).
    """
    
    def __init__(self, feature_dim: int, lr: float = 0.001):
        self.w = np.zeros(feature_dim, dtype=np.float64)
        self.b = 0.0
        self.lr = lr
    
    def reward(self, features: np.ndarray) -> np.ndarray:
        """
        Compute reward for each candidate.
        
        Args:
            features: (n_candidates, feature_dim)
        Returns:
            rewards: (n_candidates,)
        """
        return features @ self.w + self.b
    
    def softmax_probs(self, features: np.ndarray) -> np.ndarray:
        """
        Compute softmax probabilities over candidates.
        
        Args:
            features: (n_candidates, feature_dim)
        Returns:
            probs: (n_candidates,) summing to 1
        """
        rewards = self.reward(features)
        # Numerically stable softmax
        rewards -= rewards.max()
        exp_r = np.exp(rewards)
        return exp_r / exp_r.sum()
    
    def train_step(self, features: np.ndarray, expert_idx: int) -> float:
        """
        One gradient step on a single sample.
        
        The gradient of -log π(a* | s) w.r.t. w is:
            ∂L/∂w = -φ(s, a*) + Σ_a' π(a'|s) φ(s, a')
            
        i.e., the expected feature under the current policy minus the expert's feature.
        
        Args:
            features: (n_candidates, feature_dim)
            expert_idx: index of the expert action in candidates
            
        Returns:
            loss: negative log-likelihood for this sample
        """
        probs = self.softmax_probs(features)  # (n_candidates,)
        
        # Loss
        loss = -np.log(probs[expert_idx] + 1e-10)
        
        # Gradient: expected feature - expert feature
        expected_feature = probs @ features  # (feature_dim,)
        expert_feature = features[expert_idx]  # (feature_dim,)
        
        grad_w = expected_feature - expert_feature
        grad_b = 1.0 - probs[expert_idx]  # not really needed but included
        
        # Update
        self.w -= self.lr * grad_w
        self.b -= self.lr * grad_b
        
        return float(loss)
    
    def get_weights(self) -> dict:
        """Return learned weights for inspection."""
        return {'w': self.w.copy(), 'b': self.b}


# ──────────────────────────────────────────────
# MLP Reward Model (numpy-only, no PyTorch)
# ──────────────────────────────────────────────

class MLPRewardModel:
    """
    Two-layer MLP reward: R(s, a) = w2 · relu(W1 · φ(s,a) + b1) + b2
    Trained with softmax cross-entropy (listwise).
    """
    
    def __init__(self, feature_dim: int, hidden_dim: int = 64, lr: float = 0.001):
        self.lr = lr
        scale1 = np.sqrt(2.0 / feature_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        
        rng = np.random.RandomState(config.RANDOM_SEED)
        self.W1 = rng.randn(feature_dim, hidden_dim).astype(np.float64) * scale1
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = rng.randn(hidden_dim).astype(np.float64) * scale2
        self.b2 = 0.0
    
    def reward(self, features: np.ndarray) -> np.ndarray:
        """Compute reward for each candidate. features: (n_candidates, feature_dim)"""
        h = features @ self.W1 + self.b1  # (n_candidates, hidden)
        h = np.maximum(h, 0)  # ReLU
        return h @ self.w2 + self.b2  # (n_candidates,)
    
    def softmax_probs(self, features: np.ndarray) -> np.ndarray:
        rewards = self.reward(features)
        rewards -= rewards.max()
        exp_r = np.exp(rewards)
        return exp_r / exp_r.sum()
    
    def train_step(self, features: np.ndarray, expert_idx: int) -> float:
        """
        One gradient step with backpropagation through the MLP.
        """
        n_cand, d = features.shape
        
        # Forward pass
        z1 = features @ self.W1 + self.b1       # (n_cand, hidden)
        h1 = np.maximum(z1, 0)                   # ReLU
        rewards = h1 @ self.w2 + self.b2          # (n_cand,)
        
        # Softmax
        rewards_shifted = rewards - rewards.max()
        exp_r = np.exp(rewards_shifted)
        probs = exp_r / exp_r.sum()               # (n_cand,)
        
        # Loss
        loss = -np.log(probs[expert_idx] + 1e-10)
        
        # Backward pass
        # dL/d_rewards = probs - one_hot(expert)
        d_rewards = probs.copy()
        d_rewards[expert_idx] -= 1.0               # (n_cand,)
        
        # dL/d_w2 = h1^T @ d_rewards
        grad_w2 = h1.T @ d_rewards                 # (hidden,)
        grad_b2 = d_rewards.sum()
        
        # dL/d_h1 = d_rewards (outer) w2
        d_h1 = np.outer(d_rewards, self.w2)        # (n_cand, hidden)
        
        # ReLU backward
        d_z1 = d_h1 * (z1 > 0).astype(np.float64)  # (n_cand, hidden)
        
        # dL/d_W1 = features^T @ d_z1
        grad_W1 = features.T @ d_z1                # (d, hidden)
        grad_b1 = d_z1.sum(axis=0)                 # (hidden,)
        
        # Update
        self.W1 -= self.lr * grad_W1
        self.b1 -= self.lr * grad_b1
        self.w2 -= self.lr * grad_w2
        self.b2 -= self.lr * grad_b2
        
        return float(loss)
    
    def get_weights(self) -> dict:
        return {
            'W1': self.W1.copy(), 'b1': self.b1.copy(),
            'w2': self.w2.copy(), 'b2': self.b2
        }


# ──────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────

def prescale_features(samples: dict, scaler: StandardScaler) -> np.ndarray:
    """
    Pre-scale all features once (avoids calling scaler.transform in inner loop).
    
    Args:
        samples: dict with 'features' of shape (N, C, D)
        scaler: fitted StandardScaler
    Returns:
        scaled: np.ndarray of shape (N, C, D)
    """
    features = samples['features']  # (N, C, D)
    N, C, D = features.shape
    flat = features.reshape(N * C, D)
    flat_scaled = scaler.transform(flat)
    return flat_scaled.reshape(N, C, D).astype(np.float64)


def train_irl(model, train_features_scaled: np.ndarray, train_positive_idx: np.ndarray,
              valid_features_scaled: np.ndarray, valid_positive_idx: np.ndarray,
              n_epochs: int = 50) -> dict:
    """
    Train the IRL reward model on pre-scaled features.
    
    Args:
        model: RewardModel (Linear or MLP)
        train_features_scaled: (N, 100, 44) pre-scaled
        train_positive_idx: (N,)
        valid_features_scaled: (N_val, 100, 44) pre-scaled
        valid_positive_idx: (N_val,)
        n_epochs: number of training epochs
    
    Returns:
        training_log: dict with losses and metrics per epoch
    """
    N = train_features_scaled.shape[0]
    
    training_log = {'epoch_loss': [], 'valid_metrics': []}
    
    rng = np.random.RandomState(config.RANDOM_SEED)
    
    for epoch in range(n_epochs):
        # Shuffle training samples
        perm = rng.permutation(N)
        total_loss = 0.0
        
        for idx in perm:
            X = train_features_scaled[idx]  # (100, 44) already scaled
            expert = train_positive_idx[idx]
            
            loss = model.train_step(X, expert)
            total_loss += loss
        
        avg_loss = total_loss / N
        training_log['epoch_loss'].append(avg_loss)
        
        # Validate every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            valid_rankings = rank_with_reward_prescaled(model, valid_features_scaled, valid_positive_idx)
            valid_metrics = evaluate_all(valid_rankings, config.EVAL_K_VALUES)
            training_log['valid_metrics'].append({
                'epoch': epoch + 1,
                **valid_metrics
            })
            
            hr10 = valid_metrics['HR@10']
            ndcg10 = valid_metrics['NDCG@10']
            print(f"  Epoch {epoch+1:3d}/{n_epochs}: "
                  f"loss={avg_loss:.4f}, "
                  f"HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}")
    
    return training_log


def rank_with_reward_prescaled(model, features_scaled: np.ndarray, positive_idx: np.ndarray) -> list:
    """
    Rank candidates using the learned reward function on pre-scaled features.
    
    Returns:
        List of ranks (1-indexed) of the positive item.
    """
    N = features_scaled.shape[0]
    rankings = []
    
    for i in range(N):
        rewards = model.reward(features_scaled[i])  # (100,)
        
        sorted_indices = np.argsort(-rewards)
        pos = positive_idx[i]
        rank = np.where(sorted_indices == pos)[0][0] + 1
        rankings.append(rank)
    
    return rankings


def main():
    print("=" * 60)
    print("  Step 4: IRL Reward Model")
    print("=" * 60)
    
    # Load data
    print("\n[4.1] Loading data...")
    train_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "train_samples.pkl"))
    valid_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "valid_samples.pkl"))
    test_samples = load_pickle(os.path.join(config.OUTPUT_DIR, "test_samples.pkl"))
    scaler = load_pickle(os.path.join(config.OUTPUT_DIR, "scaler.pkl"))
    
    print(f"  Train: {train_samples['features'].shape}")
    print(f"  Valid: {valid_samples['features'].shape}")
    print(f"  Test:  {test_samples['features'].shape}")
    
    # ──────────────────────────────────────────
    # Pre-scale all features once (major speedup)
    # ──────────────────────────────────────────
    print("\n[4.2] Pre-scaling features...")
    train_scaled = prescale_features(train_samples, scaler)
    valid_scaled = prescale_features(valid_samples, scaler)
    test_scaled = prescale_features(test_samples, scaler)
    print(f"  Done. Train: {train_scaled.shape}, Valid: {valid_scaled.shape}, Test: {test_scaled.shape}")
    
    # ──────────────────────────────────────────
    # Train Linear IRL
    # ──────────────────────────────────────────
    print("\n[4.3] Training Linear IRL reward model...")
    linear_model = LinearRewardModel(
        feature_dim=config.FEATURE_DIM,
        lr=config.IRL_LR
    )
    
    linear_log = train_irl(
        linear_model, train_scaled, train_samples['positive_idx'],
        valid_scaled, valid_samples['positive_idx'],
        n_epochs=config.IRL_EPOCHS
    )
    
    # Evaluate linear model on test
    print("\n[4.4] Linear IRL - Test evaluation...")
    linear_test_rankings = rank_with_reward_prescaled(linear_model, test_scaled, test_samples['positive_idx'])
    linear_test_metrics = evaluate_all(linear_test_rankings, config.EVAL_K_VALUES)
    print_metrics(linear_test_metrics, "Linear IRL (Test)")
    
    # ──────────────────────────────────────────
    # Train MLP IRL
    # ──────────────────────────────────────────
    print("\n[4.5] Training MLP IRL reward model...")
    mlp_model = MLPRewardModel(
        feature_dim=config.FEATURE_DIM,
        hidden_dim=config.IRL_HIDDEN_DIM,
        lr=config.IRL_LR
    )
    
    mlp_log = train_irl(
        mlp_model, train_scaled, train_samples['positive_idx'],
        valid_scaled, valid_samples['positive_idx'],
        n_epochs=config.IRL_EPOCHS
    )
    
    # Evaluate MLP model on test
    print("\n[4.6] MLP IRL - Test evaluation...")
    mlp_test_rankings = rank_with_reward_prescaled(mlp_model, test_scaled, test_samples['positive_idx'])
    mlp_test_metrics = evaluate_all(mlp_test_rankings, config.EVAL_K_VALUES)
    print_metrics(mlp_test_metrics, "MLP IRL (Test)")
    
    # ──────────────────────────────────────────
    # Feature importance (linear model)
    # ──────────────────────────────────────────
    print("\n[4.7] Linear IRL feature weights (top 10 by magnitude)...")
    weights = linear_model.get_weights()
    w = weights['w']
    
    # Map indices to feature names
    feature_names = []
    for g in config.ALL_GENRES:
        feature_names.append(f"user_{g}")
    feature_names.extend(["user_activity", "user_recency"])
    for g in config.ALL_GENRES:
        feature_names.append(f"cand_{g}")
    feature_names.extend(["cand_popularity", "genre_match"])
    
    sorted_idx = np.argsort(-np.abs(w))
    for i in sorted_idx[:10]:
        print(f"  {feature_names[i]:25s}: {w[i]:+.4f}")
    
    # ──────────────────────────────────────────
    # Save everything
    # ──────────────────────────────────────────
    print("\n[4.8] Saving results...")
    
    irl_results = {
        'linear_test_metrics': linear_test_metrics,
        'linear_test_rankings': linear_test_rankings,
        'linear_log': linear_log,
        'linear_weights': weights,
        'mlp_test_metrics': mlp_test_metrics,
        'mlp_test_rankings': mlp_test_rankings,
        'mlp_log': mlp_log,
        'feature_names': feature_names,
    }
    save_pickle(irl_results, os.path.join(config.OUTPUT_DIR, "irl_results.pkl"))
    
    save_json({
        'linear_test': linear_test_metrics,
        'mlp_test': mlp_test_metrics,
    }, os.path.join(config.OUTPUT_DIR, "irl_metrics.json"))
    
    save_pickle(linear_model, os.path.join(config.OUTPUT_DIR, "irl_linear_model.pkl"))
    save_pickle(mlp_model, os.path.join(config.OUTPUT_DIR, "irl_mlp_model.pkl"))
    
    print("\n" + "=" * 60)
    print("  Step 4 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
