# Development Log: IRL + PersonaAgent on MovieLens

---

## 2026-03-05: Project Setup

### Context
Extending PersonaAgent GraphRAG framework with Inverse RL on MovieLens data.
Goal: Learn a latent reward function from user behavior trajectories, use it to re-rank movie candidates.

### Decisions Made (from discussion)
- **Dataset:** MovieLens ml-latest-small for prototyping, ml-25m for final experiments
- **Task:** Next positive item prediction (not movie tagging, not rating prediction)
- **IRL algorithm:** Softmax reward model (MaxEnt IRL equivalent)
- **Phased approach:** Flat features first (Phase 0), GraphRAG features later (Phase 2)
- **Folder:** Sandboxed `irl/` folder, no changes to existing `src/`

### Files Created
- `irl/README.md` — full documentation of architecture, concepts, file structure
- `irl/DEV_LOG.md` — this file
- `irl/config.py` — centralized configuration
- `irl/utils.py` — shared helpers

---

## Step 0: Data Exploration

**File:** `step0_explore_data.py`

### What it does
- Loads ratings.csv and movies.csv
- Reports basic stats: user count, movie count, rating distribution
- Reports sparsity, ratings per user distribution
- Applies filtering (users ≥ 20 ratings, movies ≥ 10 ratings)
- Reports post-filter stats
- Counts positive interactions (rating ≥ 4.0)

### Observations
- 610 users, 9,724 movies, 100,836 ratings
- Sparsity: 98.30% (very sparse matrix)
- Rating distribution peaks at 4.0 (26.6%) — good for our positive threshold
- Positive interactions (≥ 4.0): 48,580 (48.2% of all ratings)
- After filtering (users ≥ 20, movies ≥ 10): 610 users, 2,269 movies, 81,116 ratings
- 608 users have ≥ 3 positives (eligible for train/valid/test split)
- Timestamp span: 1996–2018 (22 years)
- Tags are sparse: only 58 users tagged, 1,589 unique tags (will use in Phase 2)
- Top genres: Drama (4,361), Comedy (3,756), Thriller (1,894)

---

## Step 1: Trajectory Construction

**File:** `step1_build_trajectories.py`

### What it does
- Filters to positive-only interactions (rating ≥ 4.0)
- Sorts each user's positives by timestamp
- Time-based split: last positive → test, second-to-last → valid, rest → train
- Saves train/valid/test splits

### Design choices
- Only rating ≥ 4.0 counts as "expert action" (positive feedback)
- Users with < 3 positive interactions are dropped (need ≥ 1 train + 1 valid + 1 test)
- No session grouping — each positive interaction is one timestep

### Outputs
- 608 users with trajectories
- Train: 40,206 interactions
- Valid: 608 samples (1 per user)
- Test: 608 samples (1 per user)
- 1 user dropped (< 3 positives)
- Trajectory length: min=1, median=35, max=900, mean=66.1
- Candidate pool: 2,215 eligible movies

---

## Step 2: Feature Engineering

**File:** `step2_build_features.py`

### What it does
- Computes genre distribution from user history at each timestep
- Computes candidate movie genre vector
- Computes genre match (cosine similarity)
- Computes user activity (log interaction count)
- Computes movie popularity (log total ratings in train)
- Computes recency (normalized time since last interaction)
- Samples 99 negative candidates per positive
- Assembles feature matrices for train/valid/test

### Feature vector: 44 dimensions
- User genre distribution: 20
- Candidate genre vector: 20
- Genre match: 1
- User activity: 1
- Movie popularity: 1
- Recency: 1

### Outputs
- Training samples: 39,598 timesteps × 100 candidates × 44 features
- Valid samples: 608 × 100 × 44
- Test samples: 608 × 100 × 44
- Positive rate in flattened training data: ~1% (1/100 as expected)
- Total memory: ~700MB in feature matrices

---

## Step 3: Supervised Baseline

**File:** `step3_supervised_baseline.py`

### What it does
- Trains logistic regression on (state, action) features to predict positive vs negative
- Ranks candidates by predicted probability
- Evaluates HR@5, HR@10, NDCG@5, NDCG@10, MRR

### Results

| Metric | Random | Popularity | Supervised |
|--------|--------|------------|------------|
| HR@5 | 0.0625 | 0.2253 | **0.2664** |
| NDCG@5 | 0.0408 | 0.1551 | **0.1826** |
| HR@10 | 0.1086 | 0.3569 | **0.3931** |
| NDCG@10 | 0.0555 | 0.1976 | **0.2232** |
| MRR | 0.0618 | 0.1718 | **0.1948** |

- Train accuracy (pointwise): 73.48%
- Supervised clearly beats both random and popularity baselines
- Uses LogisticRegression with class_weight='balanced'

---

## Step 4: IRL Reward Model

**File:** `step4_irl_reward.py`

### What it does
- Defines reward function R(s,a) = w · φ(s,a) (linear) or MLP
- Trains with softmax policy loss: maximize log-probability of expert action among candidates
- Uses learned R to rank candidates at test time
- Evaluates same metrics as step 3

### Key difference from step 3
- Step 3: Binary classification (positive vs negative independently)
- Step 4: Listwise ranking (expert action vs all candidates jointly)
- This is the IRL formulation: recover reward that makes expert actions most probable

### Results

**Linear IRL (Test):**

| Metric | Supervised | IRL-Linear | Delta |
|--------|-----------|------------|-------|
| HR@5 | 0.2664 | 0.2664 | 0.0000 |
| NDCG@5 | 0.1826 | 0.1803 | -0.0023 |
| HR@10 | 0.3931 | 0.3964 | +0.0033 |
| NDCG@10 | 0.2232 | 0.2221 | -0.0011 |
| MRR | 0.1948 | 0.1918 | -0.0030 |

Linear IRL is roughly tied with supervised — expected since linear softmax ≈ logistic regression.

**MLP IRL (Test):**

| Metric | Supervised | IRL-MLP | Delta |
|--------|-----------|---------|-------|
| HR@5 | 0.2664 | **0.2780** | **+0.0116** |
| NDCG@5 | 0.1826 | **0.1931** | **+0.0105** |
| HR@10 | 0.3931 | **0.4145** | **+0.0214** |
| NDCG@10 | 0.2232 | **0.2371** | **+0.0139** |
| MRR | 0.1948 | **0.2058** | **+0.0110** |

MLP IRL improves across ALL metrics. Key: nonlinear reward function captures genre interactions.

**Top learned features (linear model):**
1. cand_popularity (+0.99) — popular movies get higher reward
2. genre_match (+0.67) — user-movie genre alignment matters
3. cand_Drama (-0.29) — Drama penalized (too common/generic)

**Training convergence:** MLP loss decreased steadily from 3.92 to 3.72 over 50 epochs.

---

## Step 5: Evaluation

**File:** `step5_evaluate.py`

### What it does
- Loads predictions from step 3 and step 4
- Computes all metrics side by side
- Generates comparison table
- Identifies cases where IRL corrected supervised ranker's mistakes

### Results

**Full comparison table (Test set):**

| Metric | Random | Popularity | Supervised | IRL-Linear | IRL-MLP |
|--------|--------|------------|-----------|------------|----------|
| HR@5 | 0.0625 | 0.2253 | 0.2664 | 0.2664 | **0.2780** |
| NDCG@5 | 0.0408 | 0.1551 | 0.1826 | 0.1803 | **0.1931** |
| HR@10 | 0.1086 | 0.3569 | 0.3931 | 0.3964 | **0.4145** |
| NDCG@10 | 0.0555 | 0.1976 | 0.2232 | 0.2221 | **0.2371** |
| MRR | 0.0618 | 0.1718 | 0.1948 | 0.1918 | **0.2058** |

**IRL-MLP correction analysis vs Supervised (@ top-10):**
- IRL hit but Supervised missed: 45 cases
- Supervised hit but IRL missed: 32 cases
- Net: IRL rescued 13 more cases than it lost
- IRL ranked better in 292/608 cases vs 244 for supervised (72 tied)

**Rank distribution of positive item:**
- Supervised: mean=24.7, median=16.0, rank=1 in 9.7% of cases
- IRL-MLP: mean=23.5, median=15.0, rank=1 in 10.9% of cases

**VERDICT: GO — IRL-MLP improves NDCG@10 by +0.0139 over Supervised. Proceed to Phase 2.**

---

## Issues & Resolutions

*(to be filled as issues arise)*

| # | Issue | Resolution | Date |
|---|-------|------------|------|
| 1 | scikit-learn not installed in venv | Installed via pip in .venv | 2026-03-06 |
| 2 | MLP IRL training too slow (scaler.transform called per-sample per-epoch) | Pre-scaled all features once before training loop — ~10x speedup | 2026-03-06 |
| 3 | step5 verdict only checked Linear IRL (tied with supervised) | Fixed to check best of Linear/MLP IRL models | 2026-03-06 |
| 4 | networkx not installed in venv | Installed via pip | 2026-03-06 |
| 5 | TF-IDF sparse mean returns np.matrix, sklearn rejects it | Added np.asarray().flatten() conversion | 2026-03-06 |
| 6 | Sparse matrix indexing with numpy int fails in scipy | Convert to Python int, use .todense() for row extraction | 2026-03-06 |
| 7 | Step 6 training samples too slow (cosine_similarity per candidate) | Precomputed dense TF-IDF vectors + concept caches before loop | 2026-03-06 |

---

## Phase 2: GraphRAG Integration

---

## Step 6: GraphRAG Knowledge Graph + Features

**File:** `step6_graphrag_features.py`

### What it does
- Builds a heterogeneous knowledge graph from MovieLens (movie/genre/concept nodes)
- Computes TF-IDF text representations for movies (title + genres + tags)
- Computes user similarity matrix (cosine on genre profiles, top-20 neighbors)
- Builds user-movie rating index for community features
- Augments the 44-dim feature vector with 4 new GraphRAG features → 48-dim total

### Graph statistics
- Movie nodes: 2,208
- Genre nodes: 20
- Concept/Tag nodes: 514 (tags with freq ≥ 2)
- Movie→Concept edges: 1,908
- Movie↔Movie edges (≥2 shared concepts): 1,513
- **Total: 2,742 nodes, 9,369 edges**
- TF-IDF vocabulary: 500 terms

### User similarity
- 608 users, top-20 similar users per user
- Average top-1 similarity: 0.9690 (genre profiles are quite similar)

### New features (indices 44–47)

| Feature | Mean | Std | Non-zero % | Description |
|---------|------|-----|------------|-------------|
| user_retrieval_sim | 0.211 | 0.150 | 97.6% | TF-IDF cosine: user history vs candidate |
| community_support | 0.326 | 0.385 | 48.5% | Fraction of similar users who rated ≥4 |
| shared_concepts | 0.237 | 0.973 | 12.6% | Tags shared between user history & candidate |
| community_avg_rating | 2.543 | 1.655 | 74.1% | Average rating from similar users |

### Outputs
- Train: (39,598, 100, 48)
- Valid: (608, 100, 48)
- Test: (608, 100, 48)
- Knowledge graph, user similarity matrix saved

---

## Step 7: Phase 2 Training & Evaluation (2×2 Ablation)

**File:** `step7_graphrag_train_eval.py`

### What it does
- Re-trains all 4 model variants: {Supervised, IRL-MLP} × {Flat 44-dim, GraphRAG 48-dim}
- Produces full comparison table and ablation analysis

### Results — Full 2×2 Ablation (Test Set)

| Metric | Sup (Flat) | Sup (GraphRAG) | IRL (Flat) | **IRL (GraphRAG)** |
|--------|-----------|---------------|-----------|-------------------|
| HR@5 | 0.2664 | 0.2747 | 0.2780 | **0.3059** |
| NDCG@5 | 0.1826 | 0.1864 | 0.1931 | **0.2100** |
| HR@10 | 0.3931 | 0.4046 | 0.4145 | **0.4523** |
| NDCG@10 | 0.2232 | 0.2278 | 0.2371 | **0.2578** |
| MRR | 0.1948 | 0.1975 | 0.2058 | **0.2205** |

### Ablation Analysis (NDCG@10)

**Effect of GraphRAG features:**
- Supervised: 0.2232 → 0.2278 (Δ=+0.0046)
- IRL-MLP: 0.2371 → 0.2578 (**Δ=+0.0208**)
- GraphRAG helps IRL 4.5× more than it helps supervised!

**Effect of IRL (vs Supervised):**
- Flat features: 0.2232 → 0.2371 (Δ=+0.0139)
- GraphRAG features: 0.2278 → 0.2578 (**Δ=+0.0300**)
- IRL benefit doubles when GraphRAG features are available!

**Combined improvement (Supervised-Flat → IRL-GraphRAG):**
- NDCG@10: 0.2232 → 0.2578 (**Δ=+0.0346, +15.5% relative**)
- HR@10: 0.3931 → 0.4523 (**Δ=+0.0592, +15.1% relative**)

### Key Insight
GraphRAG and IRL are **synergistic** — each amplifies the other's benefit. The IRL reward model can exploit the richer graph features more effectively than a supervised classifier, because the listwise training naturally leverages the community support and concept overlap signals.

### VERDICT: GO — IRL + GraphRAG is the winning combination. Ready for Phase 3 (scale to ml-25m).

---

## Phase 3: LLM Ranker Integration

### 2026-03-09: Design Decision

**Architecture C chosen:** IRL filters top-10 from 100 candidates → LLM re-ranks only the top-10.

**Why Architecture C:**
- 10× cheaper than scoring all 100 candidates with LLM
- IRL acts as a fast, cheap filter (removes obvious bad candidates)
- LLM applies nuanced text understanding only on the shortlist
- Clean research story: "IRL narrows the field, LLM makes the final call"

**LLM model:** GPT-4o-mini via OpenAI API (user has key)

**Cost estimate:**
- 608 test samples × 10 candidates each = 6,080 LLM calls
- ~500 tokens per call → ~3M tokens total
- GPT-4o-mini cost: ~$0.45 for full test set

### Models to compare:

| Variant | How it works |
|---------|-------------|
| LLM-only | LLM scores all 100 candidates (no IRL) — expensive but pure baseline |
| LLM-top10 | LLM scores random top-10 from 100 (no IRL, just random shortlist) |
| IRL→LLM | IRL filters top-10 → LLM re-ranks (Architecture C, our method) |
| IRL-only | MLP IRL scores all 100 (already have from Phase 2) |

This gives a clean ablation: LLM-only vs IRL→LLM shows if IRL pre-filtering helps.

---

## Step 8: LLM Ranker

**File:** `step8_llm_ranker.py`

### What it does
1. Loads IRL-MLP model (GraphRAG, 48-dim) from Phase 2
2. For each test sample: IRL ranks 100 candidates → takes top-10
3. Builds natural language prompt for each of the 10 candidates
4. Calls OpenAI API to score each (1–5 scale)
5. Re-ranks by LLM score (ties broken by IRL score)
6. Evaluates HR@K, NDCG@K, MRR
7. Also runs LLM-only baseline (random top-10, no IRL filtering)
8. Caches all LLM responses to avoid paying twice on re-runs

### Prompt template
Each candidate scored with personalized prompt containing:
- User genre preferences from history
- User's recent high-rated movie titles
- Community patterns from similar users
- Candidate movie details (title, genres, tags)
- IRL confidence score

### Outputs
- IRL top-10 recall: 0.4523 (275/608 positives retained in shortlist)
- Total LLM calls: ~6,080 for IRL→LLM + ~6,080 for LLM-only = ~12,160
- Cache: all responses cached to disk, re-runs are free
- Model: GPT-4o-mini

### Results — Phase 3 LLM Ranker (n=608, full test set)

| Metric | IRL-only (MLP) | LLM-only (random top-10) | **IRL→LLM (Arch C)** |
|--------|:-:|:-:|:-:|
| HR@5 | **0.306** | 0.076 | 0.301 |
| NDCG@5 | **0.210** | 0.046 | 0.205 |
| HR@10 | **0.452** | 0.107 | **0.452** |
| NDCG@10 | **0.258** | 0.056 | 0.255 |
| MRR | **0.221** | 0.063 | 0.208 |

### Analysis

1. **LLM-only (random top-10) is terrible** — without IRL filtering, random shortlisting gives the LLM mostly irrelevant candidates. HR@10 = 0.107, barely above random baseline (0.109).

2. **IRL→LLM ≈ IRL-only** — the LLM re-ranking of IRL's top-10 doesn't improve over IRL alone. In fact it slightly hurts on some metrics (MRR: 0.208 vs 0.221).

3. **Why LLM re-ranking doesn't help here:**
   - IRL top-10 recall is only 45.2% — when the positive isn't in the top-10, nothing the LLM does can fix it
   - Among the cases where positive IS in top-10, the LLM needs to correctly identify it — but GPT-4o-mini's 1-5 scoring on movie descriptions is too coarse to distinguish among IRL's already-good shortlist
   - The LLM scores are dominated by genre match and popular movies — information already captured in the features

4. **The IRL pre-filter IS the value** — it correctly identifies 45.2% of positives in a 10% shortlist (4.5× better than random). The LLM doesn't add incremental value on top.

### Key Insight
On this dataset/task, the IRL reward model already captures the relevant preference signal. The LLM adds text understanding but that's redundant with the genre/tag features already in the reward model. LLM re-ranking may help more on tasks where content understanding matters (e.g., distinguishing movies with similar genres but different themes) or with a larger candidate set where IRL recall is higher.

---

### GPT-5.2 Comparison (2026-03-09)

Ran the same pipeline with `gpt-5.2` to check if a stronger model helps.

**Results (n=608, full test set):**

| Metric | IRL-only | IRL→LLM (4o-mini) | IRL→LLM (5.2) |
|--------|:-:|:-:|:-:|
| HR@5 | 0.306 | 0.301 | **0.309** |
| NDCG@5 | **0.210** | 0.205 | 0.207 |
| HR@10 | **0.452** | **0.452** | **0.452** |
| NDCG@10 | **0.258** | 0.255 | 0.254 |
| MRR | **0.221** | 0.208 | 0.207 |

**Conclusion:** GPT-5.2 does not meaningfully improve over GPT-4o-mini for re-ranking.
The bottleneck is IRL top-10 recall (45.2%), not LLM reasoning ability.
Both LLMs slightly hurt MRR compared to IRL-only. The IRL reward function is sufficient.

**Issues encountered:**
- GPT-5.2 requires `max_completion_tokens` instead of `max_tokens` (API param change). Fixed with model-version detection.
- Added model-specific cache directories to avoid mixing responses between models.
- Added periodic cache saves every 50 samples to survive network drops.

---

### GraphRAG→LLM Variant Added (2026-03-18)

Identified a gap: "LLM-only" was using random candidate selection, not GraphRAG retrieval.
Added two new variants to make the comparison fair:

- **GraphRAG-only**: Rank all 100 candidates by weighted sum of 4 GraphRAG features
- **GraphRAG→LLM**: GraphRAG selects top-10, then GPT-5.2 re-ranks

**Results (n=608, GPT-5.2):**

| Variant | Top-10 Recall | HR@10 | NDCG@10 | MRR |
|---------|:--:|:--:|:--:|:--:|
| LLM-only (random) | 10.0% | 0.107 | 0.056 | 0.063 |
| GraphRAG-only | 22.9% | 0.229 | 0.105 | 0.097 |
| GraphRAG→LLM | 22.9% | 0.229 | **0.127** | **0.116** |
| **IRL-only** | — | **0.452** | **0.258** | **0.221** |
| IRL→LLM | 45.2% | **0.452** | 0.254 | 0.207 |

**Key new insight:** IRL retrieval recall (45.2%) is 2× better than GraphRAG retrieval recall (22.9%).
The LLM DOES help when the retriever is weak (GraphRAG: +21% NDCG@10 from LLM re-ranking).
But the LLM doesn't help when the retriever is strong (IRL: -1.6% NDCG@10 from LLM re-ranking).
IRL-only beats GraphRAG→LLM by +103% on NDCG@10. The learned reward function is the core value.

---

## Step 9: Improved IRL+LLM (Listwise Ranking + α-Tuning)

**File:** `step9_improved_llm.py`

### 2026-03-18: Design and Implementation

**Problem with step8:** Pointwise 1-5 scoring created tied scores; LLM could only see top-10 (low recall); LLM score overrode IRL completely.

**Three fixes applied:**
1. **Top-20 instead of top-10** → IRL recall: 45.2% → 62.7%
2. **Listwise ranking prompt** → "Rank these 20 movies" in one API call, no ties
3. **Learned α** → final_rank = α·LLM_rank + (1-α)·IRL_rank, tuned on validation

**Cost:** 608 test + 608 valid = 1,216 API calls (vs 12,160 in step8). 10× cheaper.

### Results (n=608, GPT-5.2, top-20, α=0.6)

| Metric | IRL-only | LLM-only (α=1) | **IRL+LLM (α=0.6)** |
|--------|:-:|:-:|:-:|
| HR@5 | 0.306 | 0.289 | **0.329** |
| HR@10 | 0.452 | 0.444 | **0.487** |
| NDCG@10 | 0.258 | 0.237 | **0.266** |
| MRR | **0.221** | 0.195 | 0.216 |

**IRL+LLM beats IRL-only on HR@5, HR@10, NDCG@5, NDCG@10!**

Best α = 0.6 (tuned on validation). Sweet spot is α=0.3–0.7.
Both pure IRL (α=0) and pure LLM (α=1) are worse than the combination.

### What made the difference
- Top-20 recall (62.7%) lifted the ceiling — LLM can now rescue positives at IRL positions 11–20
- Listwise prompt eliminates tied scores — forced complete ordering
- Learned α keeps IRL's signal (40% weight) while letting LLM contribute (60%)

---

## ML-1M Scale-Up (2026-03-19)

### What changed
- Added `DATASET` switch to config.py ("ml-1m" or "ml-latest-small")
- Added dataset-aware loaders: `load_ratings()`, `load_movies()`, `load_tags()` in utils.py
- ml-1m uses `::` delimiter, no header, `Children's` → `Children` genre rename
- No tags.csv → `shared_concepts` feature = 0, no concept nodes in graph
- Added `MAX_TRAIN_STEPS_PER_USER = 100` cap to manage memory (320K train samples)
- Reduced IRL epochs to 20 for ml-1m (vs 50 for small) to manage runtime
- Outputs go to `outputs_ml-1m/` (separate from small dataset outputs)
- Optimized `sample_negatives()` with rejection sampling for speed

### Code changes
~25 lines changed across: config.py, utils.py, step0, step1, step6, step8, step9.
No architectural changes. All steps run identically.

### ML-1M Results Summary

**Phase 0+2 (ml-1m, 4294 test users):**

| Model | HR@10 | NDCG@10 | MRR |
|-------|:--:|:--:|:--:|
| Random | 0.103 | 0.047 | 0.054 |
| Supervised (Flat) | 0.461 | 0.242 | 0.199 |
| **IRL-MLP (Flat)** | **0.481** | **0.260** | **0.217** |
| IRL-MLP (GraphRAG) | 0.487 | 0.259 | 0.213 |

IRL > Supervised confirmed on 1M ratings (+7.6% NDCG@10).
GraphRAG neutral without tags (shared_concepts = 0).

**Step 9 (ml-1m, 608 sampled users, GPT-5.2, top-20, α=0.6):**

| Model | HR@10 | NDCG@10 | MRR |
|-------|:--:|:--:|:--:|
| IRL-only | 0.502 | 0.277 | 0.231 |
| LLM-only (α=1) | 0.502 | 0.290 | 0.244 |
| **IRL+LLM (α=0.6)** | **0.515** | **0.296** | **0.248** |

IRL+LLM > IRL-only by +6.9% NDCG@10. IRL top-20 recall: 69.0%.
Best α = 0.6 (same as ml-latest-small — stable across datasets).
