# IRL-Enhanced PersonaAgent: Inverse RL for Personalized Recommendation

## Overview

This module extends the PersonaAgent GraphRAG framework with **Inverse Reinforcement Learning (IRL)** for personalized movie recommendation on the MovieLens dataset.

**Core idea:** Learn a latent reward function from users' historical movie-watching sequences (expert demonstrations), then use that reward to re-rank candidate movies — complementing GraphRAG's text-retrieval-based personalization with behavioral-sequence-based preference learning.

---

## Architecture

```
User's historical movie sequence (expert trajectory)
        │
        ▼
┌─────────────────────────────────────────────┐
│  Trajectory Construction (step1)             │
│  - Filter positive feedback (rating ≥ 4)     │
│  - Sort by timestamp                         │
│  - Time-based train/valid/test split         │
│  - Sample negative candidates                │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────┐
│  Feature Engineering (step2)                 │
│  State: user genre distribution, activity,   │
│         recency                              │
│  Action: candidate movie genre, popularity   │
│  Pair:   genre match (cosine similarity)     │
└─────────────────────┬───────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌──────────────────┐   ┌──────────────────────┐
│ Supervised Ranker │   │ IRL Reward Model      │
│ (step3 baseline) │   │ (step4)               │
│ Logistic / MLP    │   │ R(s,a) = w · φ(s,a)  │
│ Cross-entropy     │   │ Softmax policy loss   │
│ loss              │   │ (MaxEnt IRL)          │
└────────┬─────────┘   └──────────┬───────────┘
         │                        │
         └────────────┬───────────┘
                      ▼
┌─────────────────────────────────────────────┐
│  Evaluation (step5)                          │
│  HR@5, HR@10, NDCG@5, NDCG@10, MRR          │
│  Per-model comparison                        │
└─────────────────────────────────────────────┘
```

---

## File Structure

```
irl/
├── README.md                    ← This file: explains everything
├── REPORT.md                    ← Team-shareable results report
├── DEV_LOG.md                   ← Chronological coding log
├── config.py                    ← Paths, hyperparameters, constants, API keys
├── utils.py                     ← Shared helpers (metrics, I/O)
├── step0_explore_data.py        ← Data exploration and statistics
├── step1_build_trajectories.py  ← Trajectory construction pipeline
├── step2_build_features.py      ← State/action feature engineering (44-dim)
├── step3_supervised_baseline.py ← Supervised ranking baseline
├── step4_irl_reward.py          ← IRL reward model training
├── step5_evaluate.py            ← Phase 0 evaluation and comparison
├── step6_graphrag_features.py   ← Phase 2: GraphRAG graph + features (48-dim)
├── step7_graphrag_train_eval.py ← Phase 2: 2×2 ablation evaluation
├── step8_llm_ranker.py          ← Phase 3: LLM ranker (IRL→LLM pipeline)
└── outputs/                     ← Saved models, metrics, LLM cache
```

---

## Concepts

### What is Inverse RL?

- **Forward RL:** Given a reward function → find optimal actions
- **Inverse RL:** Given optimal actions (user behavior) → recover the reward function

We observe users' movie-watching sequences as "expert demonstrations" and learn what reward function would make those sequences look rational.

### Trajectory Definition

A trajectory for user $u$ is their chronological sequence of positively-rated movies:

$$\tau_u = [(s_0, a_0), (s_1, a_1), \ldots, (s_T, a_T)]$$

Where:
- **State** $s_t$ = summary of user's history up to time $t$ (genre distribution, activity level, recency)
- **Action** $a_t$ = the movie they chose at time $t$
- **Reward** $R(s_t, a_t)$ = **unknown** — this is what IRL learns

### Softmax Reward Model (Our IRL Algorithm)

We model the user's policy as a softmax over learned rewards:

$$\pi(a \mid s) = \frac{\exp(R_\theta(s, a))}{\sum_{a' \in C} \exp(R_\theta(s, a'))}$$

Training minimizes the negative log-likelihood of expert actions:

$$\mathcal{L} = -\sum_t \log \pi(a_t^* \mid s_t)$$

This is equivalent to Maximum Entropy IRL in the single-step setting.

### State Features (Phase 0)

| Feature | Dim | Description |
|---------|-----|-------------|
| User genre distribution | 20 | Fraction of past positives per genre |
| Candidate genre vector | 20 | One-hot genre of candidate movie |
| Genre match | 1 | Cosine similarity between user prefs and candidate |
| User activity | 1 | Log of interaction count so far |
| Movie popularity | 1 | Log of total ratings this movie received |
| Recency | 1 | Normalized time since user's last interaction |
| **Total** | **44** | |

### Evaluation Metrics

- **HR@K (Hit Rate):** Is the true positive in the top-K ranked list?
- **NDCG@K (Normalized Discounted Cumulative Gain):** How high is the true positive ranked?
- **MRR (Mean Reciprocal Rank):** Average of 1/rank of true positive

---

## How to Run

Each step is an independent script. Run in order:

```bash
cd irl/

# Step 0: Explore raw data
python step0_explore_data.py

# Step 1: Build trajectories (outputs to outputs/)
python step1_build_trajectories.py

# Step 2: Build features (outputs to outputs/)
python step2_build_features.py

# Step 3: Train supervised baseline
python step3_supervised_baseline.py

# Step 4: Train IRL reward model
python step4_irl_reward.py

# Step 5: Evaluate and compare
python step5_evaluate.py
```

---

## Phases

### Phase 0 (Complete): Flat Features + IRL on ml-latest-small
- Prove IRL reranking beats supervised ranking
- No graph, no LLM, just behavioral features
- **Result:** IRL-MLP beats supervised by +0.0139 NDCG@10 ✓

### Phase 2 (Complete): Add GraphRAG Features
- Built knowledge graph (2,742 nodes, 9,369 edges)
- Added 4 retrieval-based features → 48-dim total
- **Result:** IRL+GraphRAG best overall, +0.0346 NDCG@10 over baseline ✓

### Phase 3 (Current): LLM Ranker
- Architecture C: IRL filters top-10 → LLM re-ranks
- GPT-4o-mini via OpenAI API
- Compare: LLM-only vs IRL→LLM to show IRL adds value

### Phase 4 (Future): Scale to ml-25m
- Reproduce results on full dataset for paper-quality numbers

---

## Key Design Decisions

1. **Positive feedback only (rating ≥ 4):** Low ratings are noisy signals — user chose to watch but didn't enjoy. We only model "expert" choices.
2. **Movie-level actions, genre-level features:** Actions are specific movies, but features abstract to genre level. This keeps the feature space manageable.
3. **Time-based split:** Prevents data leakage. Train on past, test on future.
4. **Random negatives first:** Hard negatives added in Phase 2 only after pipeline is validated.
5. **IRL before GraphRAG:** Prove IRL works on flat features first. Graph adds complexity — isolate contributions.
