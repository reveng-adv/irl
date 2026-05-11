# GraphRAG-IRL: Personalized Recommendation with Graph-Grounded Inverse Reinforcement Learning and LLM Re-ranking

## Overview

GraphRAG-IRL is a hybrid recommendation framework that combines **graph-grounded feature construction**, **inverse reinforcement learning (IRL)**, and **persona-guided LLM re-ranking** for personalized recommendation.

The core insight: LLMs are powerful semantic reasoners but unreliable as standalone ranking engines. This framework uses IRL as the primary ranking mechanism, GraphRAG for structured feature grounding, and LLMs as complementary semantic refiners applied only to a high-quality shortlist.

**Key results:**
- IRL-MLP + GraphRAG improves NDCG@10 by **+15.7%** on MovieLens and **+16.6%** on KuaiRand over supervised baselines
- IRL and GraphRAG are **superadditive** — combined gain exceeds the sum of individual improvements
- Persona-guided LLM fusion yields up to **+16.8%** NDCG@10 over IRL-only (MovieLens, Claude Opus 4.6)

---

## Architecture

![Pipeline Architecture](figures/architecture_pipeline.drawio%20(1).png)

*Overview of the GraphRAG-IRL pipeline: user history → GraphRAG features → IRL reward model → listwise training → top-N selection → persona-guided LLM re-ranking → α-blended recommendation.*

```
User Interaction History (timestamps, ratings/clicks)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│  Knowledge Graph Construction                        │
│  • Item nodes (movies/videos)                        │
│  • Category nodes (genres/tags)                      │
│  • Concept nodes (user-generated annotations)        │
│  • Co-occurrence edges (items sharing ≥2 concepts)   │
│  • TF-IDF text index over item descriptions          │
└───────────────────────┬─────────────────────────────┘
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
┌────────────────────┐    ┌──────────────────────────┐
│ User-Specific       │    │ Community (Global)        │
│ Retrieval           │    │ Retrieval                 │
│ • Recent positives  │    │ • Community support       │
│ • Category dist.    │    │ • Community avg rating    │
│ • Concept affinity  │    │ • Shared concepts         │
└────────┬───────────┘    └──────────┬───────────────┘
         └───────────┬───────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│  Feature Engineering (44 base + 4 GraphRAG = 48 dim) │
│  • User state: genre dist, activity, recency         │
│  • Candidate: genre vector, popularity               │
│  • Interaction: cosine similarity                    │
│  • Graph: TF-IDF sim, community support,             │
│           shared concepts, community avg rating      │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│  IRL Reward Model (Maximum Entropy IRL)              │
│  R_θ(s,a) = w₂ᵀ ReLU(W₁ φ(s,a) + b₁) + b₂         │
│  Listwise softmax training objective                 │
│  → Top-N shortlist selection                         │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│  Persona-Guided LLM Re-Ranking                       │
│  • User persona (top categories + recent items)      │
│  • Community context (neighbor engagement)           │
│  • Candidate details (title, genres, tags)           │
│  • IRL confidence signal (high/medium/low)           │
│  → Listwise ranking of top-N candidates              │
└───────────────────────┬─────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│  α-Blended Score Fusion                              │
│  score(c) = α · rank_LLM(c) + (1-α) · rank_IRL(c)   │
│  α tuned per LLM on validation set                   │
└─────────────────────────────────────────────────────┘
```

---

## Project Structure

```
├── README.md                        ← This file
├── requirements.txt                 ← Python dependencies
├── figures/                         ← Paper figures
│   ├── architecture_pipeline.drawio (1).png  ← Pipeline architecture diagram
│   ├── movie_lens_IRL_LLM_comparison.png     ← Multi-LLM comparison results
│   ├── movie_lens_alpha_tuning_curves.png    ← Alpha tuning curves
│   ├── kuairand_score_fusion.png             ← KuaiRand score fusion results
│   └── kuairand_unified_progression.png      ← KuaiRand model progression
└── irl/                             ← Implementation
    ├── config.py                    ← Paths, hyperparameters, dataset selection
    ├── utils.py                     ← Shared helpers (metrics, I/O)
    ├── step0_explore_data.py        ← Data exploration and statistics
    ├── step1_build_trajectories.py  ← Trajectory construction (MDP formulation)
    ├── step2_build_features.py      ← Behavioral feature engineering (44-dim)
    ├── step3_supervised_baseline.py ← Pointwise supervised baseline (LogReg)
    ├── step4_irl_reward.py          ← MaxEnt IRL reward model (Linear + MLP)
    ├── step5_evaluate.py            ← Evaluation and comparison
    ├── step6_graphrag_features.py   ← Knowledge graph + GraphRAG features (+4 dim)
    ├── step7_graphrag_train_eval.py ← IRL+GraphRAG ablation (2×2 design)
    ├── step8_llm_ranker.py          ← Pointwise LLM scoring with persona prompts
    ├── step9_improved_llm.py        ← Listwise LLM re-ranking + α-fusion
    ├── DEV_LOG.md                   ← Development log
    └── REPORT.md                    ← Results report
```

---

## Method

### 1. Trajectory Construction (MDP Formulation)

User interaction sequences are modeled as expert demonstrations. Each user's chronological sequence of positively-rated items forms a trajectory τ_u = [(s₀, a₀), ..., (s_T, a_T)] where:
- **State s_t**: user context at time t (history, preferences, graph context)
- **Action a_t**: item selected from candidate set
- **Reward R_θ(s_t, a_t)**: latent function learned from demonstrations

### 2. Heterogeneous Knowledge Graph

A graph G = (V, E) with three node types:
- **Item nodes**: movies/videos with metadata
- **Category nodes**: genres or topic tags
- **Concept nodes**: semantic tags from user annotations (filtered by min frequency)

Three edge types: Item→Category, Item→Concept, Item↔Item (co-occurrence).

### 3. GraphRAG Retrieval

For each user state, two types of context are retrieved:
- **Individual context**: recent positives, category distribution, concept affinity
- **Community context**: top-M similar users' engagement (support, avg rating, shared concepts)

### 4. IRL Reward Model

The reward is parameterized as a two-layer MLP trained with a listwise softmax objective (Maximum Entropy IRL). This jointly compares all candidates — unlike pointwise cross-entropy which scores each independently.

### 5. Persona-Guided LLM Re-Ranking

A personalized prompt is constructed containing user persona, community context, candidate details, and IRL confidence signals. The LLM produces a listwise ranking over the top-N shortlist, which is fused with IRL rankings via tunable α-blending.

---

## Datasets

| Statistic | MovieLens ml-latest-small | KuaiRand-Pure |
|-----------|--------------------------|---------------|
| Users | 608 | 10,877 |
| Items | 2,269 | 6,508 |
| Positive interactions | 41K | 434K |
| Feedback type | Rating ≥ 4 | Click |
| Concept nodes | 514 | 46 |
| Graph edges | 9,369 | 5,322+ |

Data split: time-based leave-last-two-out per user. Evaluation uses 1 positive + 99 random negatives (100-candidate ranking task).

---

## Results

### IRL + GraphRAG (No LLM)

| Dataset | Method | HR@10 | NDCG@10 | MRR | Δ NDCG@10 |
|---------|--------|-------|---------|-----|-----------|
| MovieLens | Supervised (LogReg) | 0.393 | 0.223 | 0.195 | — |
| MovieLens | IRL-MLP | 0.415 | 0.237 | 0.206 | +6.3% |
| MovieLens | **IRL-MLP + GraphRAG** | **0.452** | **0.258** | **0.221** | **+15.7%** |
| KuaiRand | Supervised (LogReg) | 0.548 | 0.301 | 0.246 | — |
| KuaiRand | IRL-MLP | 0.589 | 0.336 | 0.279 | +11.6% |
| KuaiRand | **IRL-MLP + GraphRAG** | **0.613** | **0.351** | **0.289** | **+16.6%** |

### Multi-LLM Comparison (MovieLens, α-fusion)

| LLM | α | HR@10 | NDCG@10 | Δ over IRL |
|-----|---|-------|---------|------------|
| None (IRL only) | — | .515 | .292 | — |
| GPT-5.2 | 0.6 | .515 | .296 | +1.4% |
| Qwen3-235B | 0.4 | .521 | .300 | +2.7% |
| DeepSeek | 0.7 | .536 | .305 | +4.5% |
| Claude Opus 4.6 | 0.8 | .576 | .341 | +16.8% |

![LLM Comparison](figures/movie_lens_IRL_LLM_comparison.png)

*Performance comparison across multiple LLM providers with tuned α-fusion. Stronger LLMs earn higher α weight, and all improve over the IRL-only baseline.*

![Alpha Tuning Curves](figures/movie_lens_alpha_tuning_curves.png)

*Alpha tuning curves showing optimal fusion weight per LLM on the MovieLens validation set.*

### KuaiRand Results

![KuaiRand Score Fusion](figures/kuairand_score_fusion.png)

*Score fusion results on KuaiRand-Pure across LLM providers, showing consistent +4–6% NDCG@10 gains with boost-only filtering.*

![KuaiRand Progression](figures/kuairand_unified_progression.png)

*Unified progression of model performance on KuaiRand from baseline through IRL, GraphRAG, and LLM fusion stages.*

---

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Running the Pipeline

```bash
cd irl/

# Step 0: Explore raw data
python step0_explore_data.py

# Step 1: Build trajectories (expert demonstrations)
python step1_build_trajectories.py

# Step 2: Build behavioral features (44-dim)
python step2_build_features.py

# Step 3: Train supervised baseline (LogReg)
python step3_supervised_baseline.py

# Step 4: Train IRL reward model (Linear + MLP)
python step4_irl_reward.py

# Step 5: Evaluate Phase 0 results
python step5_evaluate.py

# Step 6: Build knowledge graph + GraphRAG features (+4 dim → 48 total)
python step6_graphrag_features.py

# Step 7: Train and evaluate IRL+GraphRAG (2×2 ablation)
python step7_graphrag_train_eval.py

# Step 8: LLM pointwise scoring (requires API key)
python step8_llm_ranker.py

# Step 9: Listwise LLM re-ranking + α-fusion
python step9_improved_llm.py
```

### Configuration

Edit `irl/config.py` to:
- Switch datasets: set `DATASET = "ml-latest-small"` or `"ml-1m"`
- Configure LLM: set `OPENAI_API_KEY` env variable and adjust `LLM_MODEL`
- Tune hyperparameters: IRL learning rate, hidden dim, epochs, etc.

---

## Key Design Principles

1. **IRL as primary ranker**: The listwise softmax objective jointly compares all candidates, providing calibrated rankings that pointwise methods cannot achieve.

2. **GraphRAG for feature grounding**: Graph-derived features (community support, shared concepts) are *relative* signals — most informative when compared across candidates. IRL's listwise objective naturally exploits these relative differences.

3. **LLMs as refiners, not replacers**: LLMs provide complementary semantic judgments on a high-quality shortlist. The adaptive α-fusion ensures the pipeline never degrades below the IRL baseline regardless of LLM quality.

4. **Superadditivity by design**: Rich features alone are insufficient without a ranking objective that can leverage them. The IRL+GraphRAG combination exceeds the sum of individual contributions because the listwise objective amplifies relative graph signals.

---

## Evaluation Metrics

- **HR@K (Hit Rate)**: fraction of test samples where the positive item appears in top-K
- **NDCG@K (Normalized Discounted Cumulative Gain)**: position-aware metric rewarding higher-ranked positives
- **MRR (Mean Reciprocal Rank)**: average of 1/rank of the positive item

---

## Citation

```
@inproceedings{graphrag-irl-2026,
  title={GraphRAG-IRL: Personalized Recommendation with Graph-Grounded Inverse Reinforcement Learning and LLM Re-ranking},
  booktitle={RecSys '26},
  year={2026}
}
```

---

## License

Research code for academic use.
