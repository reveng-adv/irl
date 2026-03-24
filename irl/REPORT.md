# IRL + PersonaAgent GraphRAG: Prototype Results Report
**Date:** March 19, 2026 | **Datasets:** MovieLens ml-latest-small + ml-1m | **Status:** Phase 3 Complete on Both Datasets

---

## 1. What We're Doing

We're extending the [PersonaAgent with GraphRAG](https://arxiv.org/pdf/2511.17467) framework with **Inverse Reinforcement Learning (IRL)** to improve personalized recommendations.

**The original paper** uses a knowledge graph + LLM to classify text (news, movies, products) personalized to each user. It retrieves similar past interactions from the user's history and from a community of similar users, then feeds that context to an LLM.

**What we add:** A reward function learned from users' real behavioral sequences via IRL ─ a second opinion that scores candidates based on *what users actually did*, not just text similarity.

```
                     Existing PersonaAgent
                     ─────────────────────
  Query → GraphRAG retrieves context → LLM → single answer

                     Our Extension
                     ─────────────
  Query → GraphRAG retrieves context → LLM → top-K candidates
                                                     ↓
                          IRL reward R(state, action) scores each
                                                     ↓
                                              best candidate
```

---

## 2. Data

**Source:** [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) (prototyping dataset)

| Stat | Value |
|------|-------|
| Users | 610 |
| Movies | 9,724 |
| Ratings | 100,836 |
| Sparsity | 98.3% |
| Timestamp span | 1996–2018 (22 years) |
| Unique tags | 1,589 |

**After filtering** (users ≥ 20 ratings, movies ≥ 10 ratings):

| Stat | Value |
|------|-------|
| Users | 608 |
| Movies | 2,269 |
| Ratings | 81,116 |
| Positive ratings (≥ 4.0) | 41,423 (48.2% of total) |

**Task definition:** Given a user's chronological history of positively-rated movies, predict which movie they will positively rate next from a candidate set of 100 (1 true positive + 99 randomly sampled negatives).

**Data split (per user, by time):**

```
User's positive sequence:  [m₁, m₂, m₃, ..., m_{n-2}, m_{n-1}, m_n]
                            ─────── train ──────   valid ──┘  test ─┘
```

| Split | Samples |
|-------|---------|
| Train | 40,206 interactions → 39,598 trajectory timesteps |
| Valid | 608 (1 per user) |
| Test | 608 (1 per user) |

---

## 3. Method

### 3.1 Trajectory Construction

Each user's positively-rated movies (rating ≥ 4), sorted by timestamp, form an **expert trajectory:**

$$\tau_u = [(s_0, a_0),\; (s_1, a_1),\; \ldots,\; (s_T, a_T)]$$

- **State** $s_t$ = what we know about the user at time $t$
- **Action** $a_t$ = the movie they chose
- **Reward** = unknown ─ **this is what IRL learns**

### 3.2 Features

**Phase 0 — Flat features (44-dim):**

| Feature | Dim | Description |
|---------|-----|-------------|
| User genre distribution | 20 | Fraction of past positives per genre |
| Candidate genre vector | 20 | Multi-hot genre of candidate movie |
| Genre match | 1 | Cosine similarity between user and candidate |
| User activity | 1 | log(interaction count so far) |
| Movie popularity | 1 | log(total ratings received) |
| Recency | 1 | Time since last interaction |

**Phase 2 — GraphRAG features (4 additional, 48-dim total):**

| Feature | Description |
|---------|-------------|
| User-retrieval similarity | TF-IDF cosine between user's movie history text and candidate |
| Community support | Fraction of top-20 similar users who rated candidate ≥ 4 |
| Shared concepts | # of tags/concepts shared between user history and candidate |
| Community avg rating | Weighted avg rating from similar users |

### 3.3 Knowledge Graph (Phase 2)

Built from MovieLens movies, genres, and user tags:

| Component | Count |
|-----------|-------|
| Movie nodes | 2,208 |
| Genre nodes | 20 |
| Concept/Tag nodes | 514 |
| Movie↔Genre edges | 5,948 |
| Movie↔Concept edges | 1,908 |
| Movie↔Movie edges (shared concepts) | 1,513 |
| **Total** | **2,742 nodes, 9,369 edges** |

### 3.4 Models Compared

| Model | Training | What it learns |
|-------|----------|----------------|
| **Random** | None | Baseline: random ranking |
| **Popularity** | None | Rank by movie popularity |
| **Supervised** | Pointwise cross-entropy | P(positive \| features) independently per candidate |
| **IRL-MLP** | Listwise softmax (MaxEnt IRL) | Reward function $R(s,a)$ that makes expert actions most probable among all candidates jointly |

The IRL model uses a 2-layer MLP (44→64→1 or 48→64→1) as the reward function:

$$\pi(a \mid s) = \frac{\exp(R_\theta(s, a))}{\sum_{a' \in \text{candidates}} \exp(R_\theta(s, a'))}$$

$$\mathcal{L} = -\sum_t \log \pi(a_t^{\text{expert}} \mid s_t)$$

---

## 4. Experiments Overview

We ran **three phases** of experiments, each building on the previous:

| Phase | What | Question Answered | Models |
|-------|------|-------------------|--------|
| **Phase 0** | Flat features (44-dim), no graph | Does IRL beat supervised ranking? | Random, Popularity, Supervised, IRL-Linear, IRL-MLP |
| **Phase 2** | + GraphRAG features (48-dim) | Does the graph help? Is it synergistic with IRL? | 2×2 ablation: {Supervised, IRL} × {Flat, GraphRAG} |
| **Phase 3** | + LLM re-ranker (GPT-4o-mini, GPT-5.2) | Does an LLM add value on top of IRL? | IRL-only, LLM-only, IRL→LLM (Architecture C) |

**Total experiment conditions:** 11 unique model configurations evaluated on 608 test samples.

---

## 5. Results

### 5.1 Master Results Table (All Experiments)

| # | Model | Features | Ranker | HR@5 | HR@10 | NDCG@10 | MRR |
|---|-------|----------|--------|------|-------|---------|-----|
| 1 | Random | — | — | 0.063 | 0.109 | 0.056 | 0.062 |
| 2 | Popularity | — | Popularity | 0.225 | 0.357 | 0.198 | 0.172 |
| 3 | Supervised | Flat (44) | LogReg | 0.266 | 0.393 | 0.223 | 0.195 |
| 4 | IRL-Linear | Flat (44) | Linear | 0.266 | 0.396 | 0.222 | 0.192 |
| 5 | IRL-MLP | Flat (44) | MLP | 0.278 | 0.415 | 0.237 | 0.206 |
| 6 | Supervised | GraphRAG (48) | LogReg | 0.275 | 0.405 | 0.228 | 0.198 |
| 7 | GraphRAG-only | GraphRAG (48) | Retrieval score | 0.115 | 0.229 | 0.105 | 0.097 |
| 8 | LLM-only (random) | GraphRAG (48) | GPT-5.2 | 0.076 | 0.107 | 0.056 | 0.063 |
| 9 | GraphRAG→LLM | GraphRAG (48) | GraphRAG + GPT-5.2 | 0.150 | 0.229 | 0.127 | 0.116 |
| 10 | **IRL-MLP** | **GraphRAG (48)** | **MLP** | **0.306** | **0.452** | **0.258** | **0.221** |
| 11 | IRL→LLM (step8) | GraphRAG (48) | IRL + GPT-5.2 (pointwise) | 0.309 | 0.452 | 0.254 | 0.207 |
| 12 | IRL+LLM (step9) | GraphRAG (48) | IRL + GPT-5.2 (listwise, α=0.6) | **0.329** | **0.487** | **0.266** | 0.216 |

**Row 12 (IRL+LLM listwise with tuned α) is the new best overall configuration.**

---

### 5.2 Phase 0: Does IRL Beat Supervised? ✓ Yes

| Metric | Random | Popularity | Supervised | IRL-MLP | Δ (IRL vs Sup) |
|--------|--------|------------|-----------|---------|----------------|
| HR@5 | 0.063 | 0.225 | 0.266 | **0.278** | +0.012 |
| HR@10 | 0.109 | 0.357 | 0.393 | **0.415** | +0.022 |
| NDCG@10 | 0.056 | 0.198 | 0.223 | **0.237** | +0.014 |
| MRR | 0.062 | 0.172 | 0.195 | **0.206** | +0.011 |

**Why IRL wins:** The supervised model trains pointwise — each candidate is classified as positive/negative independently. IRL trains listwise — it sees all 100 candidates simultaneously and learns which one the expert would pick. This listwise comparison naturally produces better ranking.

**Note:** IRL-Linear ≈ Supervised (as expected — linear softmax ≈ logistic regression). The gain comes from the **nonlinear MLP** reward function, which captures genre interaction effects.

---

### 5.3 Phase 2: Does GraphRAG Help? ✓ Yes, Synergistically

```
NDCG@10 improvement breakdown:

                   Flat (44-dim)    GraphRAG (48-dim)
                   ─────────────    ─────────────────
Supervised             0.223    ─── +0.005 ──→  0.228
                         │                        │
                       +0.014                   +0.030
                         │                        │
                         ▼                        ▼
IRL-MLP                0.237    ─── +0.021 ──→  0.258  ← BEST
                                                  
Combined: 0.223 → 0.258 = +0.035 (+15.5% relative)
```

Three key findings:

1. **GraphRAG helps IRL 4.5× more than it helps Supervised** (+0.021 vs +0.005 NDCG@10). The graph features (community support, shared concepts) are *relative* signals — most useful when compared across candidates. IRL's listwise objective does this naturally; supervised pointwise classification does not.

2. **IRL's benefit doubles with GraphRAG** (+0.030 vs +0.014 NDCG@10). The richer features give the nonlinear reward model more to work with — interaction effects between community support and genre match that a linear model can't capture.

3. **The combination is superadditive.** If benefits were independent, we'd expect 0.223 + 0.014 + 0.005 = 0.242. We got 0.258 — the extra +0.016 is the synergy term.

---

### 5.4 Phase 3: Does LLM Re-Ranking Help? It Depends on the Retriever

**5 variants tested** with GPT-5.2, differing in how  candidates are selected and ranked:

| Variant | Candidate Selection | Reranker | Top-10 Recall | HR@10 | NDCG@10 | MRR |
|---------|-------------------|----------|:--:|:--:|:--:|:--:|
| LLM-only (random) | Random 10 of 100 | GPT-5.2 | 10.0% | 0.107 | 0.056 | 0.063 |
| GraphRAG-only | GraphRAG top-10 | Retrieval score | 22.9% | 0.229 | 0.105 | 0.097 |
| GraphRAG→LLM | GraphRAG top-10 | GPT-5.2 | 22.9% | 0.229 | **0.127** | **0.116** |
| **IRL-only** | IRL top-100 | MLP reward | — | **0.452** | **0.258** | **0.221** |
| IRL→LLM | IRL top-10 | GPT-5.2 | 45.2% | **0.452** | 0.254 | 0.207 |

**Five key findings:**

1. **IRL retrieval is 2× better than GraphRAG retrieval.** IRL top-10 recall = 45.2% vs GraphRAG top-10 recall = 22.9%. The learned reward function selects much better shortlists than graph-based similarity alone.

2. **LLM re-ranking helps GraphRAG retrieval.** GraphRAG→LLM outperforms GraphRAG-only on NDCG@10 (0.127 vs 0.105, +21% relative) and MRR (0.116 vs 0.097, +20%). The LLM can meaningfully re-order candidates when the retriever's ranking is imperfect.

3. **LLM re-ranking does NOT help IRL retrieval.** IRL→LLM slightly hurts NDCG@10 (0.254 vs 0.258) and MRR (0.207 vs 0.221). IRL's ranking is already good enough that the LLM can't improve it.

4. **The bottleneck is retrieval quality, not ranking quality.** GraphRAG→LLM has HR@10 = 0.229 (ceiling = recall = 22.9%), while IRL has HR@10 = 0.452. The gap is entirely in the retrieva/selection stage.

5. **IRL replaces both GraphRAG retrieval AND LLM ranking.** A single MLP reward model ($R(s,a) = \text{MLP}(\phi_{48})$) outperforms the full GraphRAG→LLM pipeline by +0.131 NDCG@10 (+103% relative).

---

### 5.5 Why Does IRL Retrieval Beat GraphRAG Retrieval?

GraphRAG retrieval uses 4 features (TF-IDF cosine, community support, shared concepts, community avg rating) with **fixed, hand-tuned weights**. IRL uses the same 4 features **plus** 44 additional features (genre distributions, popularity, recency, genre match), with **learned weights** optimized via listwise training on 39,598 expert demonstrations.

The IRL advantage comes from:
- **More features**: genre match and user activity patterns matter
- **Learned weighting**: IRL discovers that popularity (+0.99) and genre match (+0.67) are far more predictive than community support
- **Listwise objective**: IRL compares all candidates jointly, learning to discriminate the expert's actual choice

GraphRAG retrieval is a reasonable heuristic, but it can't compete with a learned retriever trained on behavioral data.

---

## 6. Discussion: What We Learned

### 6.1 The IRL Contribution is Real

Across all experimental conditions:
- IRL-MLP beats supervised ranking on all metrics
- The gain is consistent (not just one metric)
- It comes from listwise training (not just the MLP architecture — IRL-Linear ≈ Supervised)
- The absolute improvement (+15.5% NDCG@10 combined with GraphRAG) is meaningful

### 6.2 GraphRAG and IRL Are Complementary

This is the strongest finding. The two techniques serve different roles:
- **GraphRAG** provides *richer features* (community knowledge, concept overlap)
- **IRL** provides a *better learning objective* (listwise vs pointwise)

Neither alone captures both. Together they produce superadditive improvement.

### 6.3 LLMs Are Not Universal Rankers

The LLM results challenge the assumption that "just give an LLM more context and it'll rank better." In our setting:
- The LLM has no information advantage over learned features
- Its text understanding adds nothing when features already capture the relevant signal
- A trained 48-feature model outperforms a frontier LLM at personalized ranking

This has practical implications: **you don't need an LLM for every personalization task.** When the preference signal is structurally capturable (genre, community, history patterns), a lightweight learned model is cheaper, faster, and equally effective.

### 6.4 Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Small dataset (608 users) | Results may not generalize | Phase 4: scale to ml-25m |
| Random negatives only | Inflates metrics vs harder settings | Add hard negatives (genre-similar, popular) |
| 20 genres as feature space | Coarse preference modeling | Add embeddings, tag features, genome scores |
| No sequential baselines (SASRec, GRU4Rec) | Can't claim SOTA for sequential rec | Add in Phase 4 if needed |
| IRL top-10 recall ceiling (45.2%) | Limits LLM re-ranking | Increase to top-20 or top-50 |
| LLM prompt uses same info as features | Can't show LLM content understanding value | Use richer text (plot summaries, reviews) |

---

## 7. Top Learned Reward Weights (Linear IRL)

| Feature | Weight | Interpretation |
|---------|--------|----------------|
| cand_popularity | +0.99 | Popular movies get higher reward |
| genre_match | +0.67 | User-candidate genre alignment is key |
| cand_Drama | −0.29 | Drama penalized (too common/generic) |
| cand_Action | −0.22 | Action similarly down-weighted |
| cand_Animation | +0.11 | Animation rewarded (niche = informative) |
| cand_War | +0.10 | War films rewarded (distinctive genre) |

---

## 8. Infrastructure

| Aspect | Detail |
|--------|--------|
| Language | Python 3.12 |
| Dependencies | numpy, pandas, scikit-learn, networkx, openai |
| GPU required? | No — all CPU, ~10 min for Phases 0–2 |
| Graph build time | < 10 seconds |
| IRL training time | ~5 min (50 epochs, 39K samples) |
| LLM eval cost | ~$0.50 per model (6,080 calls × GPT-4o-mini) |
| LLM eval time | ~30 min per model |
| Code location | `irl/` folder (sandboxed, no changes to `src/`) |
| Pipeline | 8 step scripts run sequentially |

---

## 9. ML-1M Results (Scale-Up Validation)

### 9.1 Dataset

| Stat | ml-latest-small | ml-1m |
|------|:-:|:-:|
| Ratings | 100K | 1M |
| Users (filtered) | 608 | 4,294 |
| Movies (filtered) | 2,269 | 3,043 |
| Positive ratings | 41K | 537K |
| Train timesteps | 39,598 | 320,621 |
| Test users | 608 | 4,294 (608 sampled for LLM) |
| Has tags? | ✓ (3,683) | ✗ |
| Trajectory cap | None | 100 per user |

### 9.2 Phase 0+2: IRL vs Supervised (ml-1m)

| Metric | Random | Popularity | Supervised (Flat) | Supervised (GraphRAG) | IRL-MLP (Flat) | IRL-MLP (GraphRAG) |
|--------|:-:|:-:|:-:|:-:|:-:|:-:|
| HR@5 | 0.054 | 0.251 | 0.297 | 0.293 | **0.315** | **0.324** |
| HR@10 | 0.103 | 0.389 | 0.461 | 0.463 | 0.481 | **0.487** |
| NDCG@10 | 0.047 | 0.202 | 0.242 | 0.243 | **0.260** | 0.259 |
| MRR | 0.054 | 0.170 | 0.199 | 0.200 | **0.217** | 0.213 |

**Observations:**
- **IRL-MLP beats supervised on all metrics** — consistent with ml-latest-small ✓
- **GraphRAG features are nearly neutral** on ml-1m (Δ ≈ ±0.001 NDCG@10) — explained in Section 9.5 below
- **IRL improvement over supervised: +7.6% NDCG@10 relative** (vs +6.2% on small dataset — slightly larger effect with more training data)

### 9.3 Step 9: IRL+LLM on ml-1m (n=608 sampled, GPT-5.2, top-20)

| Metric | IRL-only | LLM-only (α=1) | **IRL+LLM (α=0.6)** |
|--------|:-:|:-:|:-:|
| HR@5 | 0.349 | 0.357 | **0.362** |
| HR@10 | 0.502 | 0.502 | **0.515** |
| NDCG@10 | 0.277 | 0.290 | **0.296** |
| MRR | 0.231 | 0.244 | **0.248** |

**IRL+LLM (α=0.6) again beats IRL-only — now on a 10× larger dataset!**

- IRL top-20 recall: **69.0%** (vs 62.7% on small dataset — more training data = better retrieval)
- Best α = 0.6 (same as ml-latest-small — the balance holds across datasets)
- The LLM adds real value: NDCG@10 +0.019 (+6.9% relative over IRL-only)

### 9.4 Cross-Dataset Comparison

| Finding | ml-latest-small (100K) | ml-1m (1M) | Consistent? |
|---------|:-:|:-:|:-:|
| IRL > Supervised | +6.2% NDCG@10 | +7.6% NDCG@10 | ✓ (stronger on larger data) |
| GraphRAG helps IRL | +8.1% NDCG@10 | ~0% NDCG@10 | ✗ (needs tags for concept features) |
| IRL+LLM > IRL-only | +3.1% NDCG@10 | +6.9% NDCG@10 | ✓ (stronger on larger data) |
| Best α | 0.6 | 0.6 | ✓ (exact match) |
| IRL top-20 recall | 62.7% | 69.0% | ✓ (more data = better recall) |

### 9.5 Why GraphRAG Lost Its Advantage on ml-1m (Deep Dive)

On ml-latest-small, adding GraphRAG features boosted IRL by +0.021 NDCG@10. On ml-1m, the boost was -0.001 (neutral). This is the only finding that didn't replicate across datasets. Here's why:

**What happened to each of the 4 GraphRAG features on ml-1m:**

| Feature | ml-latest-small | ml-1m | Status |
|---------|:-:|:-:|--------|
| `user_retrieval_sim` | mean=0.211, 97.6% nonzero | mean=0.192, 92.1% nonzero | Works but weaker (TF-IDF built from title+genres only, no tags → less discriminative) |
| `community_support` | mean=0.326, 48.5% nonzero | mean=0.244, 32.9% nonzero | Works but sparser (4,294 users, chance a movie was rated by top-20 neighbors drops) |
| `shared_concepts` | mean=0.237, 12.6% nonzero | **mean=0.000, 0.0% nonzero** | **Completely dead** — no tags.csv in ml-1m → no concept nodes → always 0 |
| `community_avg_rating` | mean=2.543, 74.1% nonzero | mean=1.675, 50.0% nonzero | Works but noisier (same sparsity issue) |

**Why `shared_concepts` was the critical feature:**

Tags in ml-latest-small are semantic descriptors like `"psychological"`, `"dark humor"`, `"twist ending"`, `"visually appealing"`. These capture meaning *beyond* genre labels.

Consider two movies, both labeled `Crime, Thriller`:
- *The Silence of the Lambs* — tags: `psychological`, `serial killer`, `suspense`
- *The Italian Job* — tags: `heist`, `fun`, `cars`

**With tags:** These movies have different concept nodes in the graph. A user who watched psychological thrillers has high concept overlap with *Silence of the Lambs* but low overlap with *Italian Job*. The `shared_concepts` feature distinguishes them.

**Without tags (ml-1m):** Both are just `Crime|Thriller`. The TF-IDF representation is `"Silence of the Lambs Crime Thriller"` vs `"Italian Job Crime Thriller"` — nearly identical. The system cannot distinguish sub-genre preferences.

**What the ml-1m graph actually looks like vs ml-latest-small:**

```
ml-latest-small graph:                ml-1m graph:
  2,208 movie nodes                     3,039 movie nodes
  20 genre nodes                        20 genre nodes  
  514 concept/tag nodes     ← GONE      0 concept nodes
  1,908 movie→concept edges ← GONE      0 concept edges
  1,513 movie↔movie edges   ← GONE      0 similarity edges
  ────────────────                      ────────────────
  9,369 total edges                     5,322 total edges (only movie→genre)
```

The ml-1m graph is just a **genre membership lookup**: "Toy Story → Animation, Children, Comedy". This is the *exact same information* already encoded in the flat features (candidate genre vector at indices 22–41). The graph adds nothing new.

**The lesson:** GraphRAG's value comes from **rich, fine-grained metadata** (tags, descriptions, reviews) flowing through the graph — not from the graph structure itself. A movie-genre bipartite graph is redundant with genre features. This is an important finding: *if your knowledge graph only captures information already in the feature vector, it won't help.*

**How to restore GraphRAG's benefit on ml-1m:**
- Import tag genome from ml-25m (same movie IDs, has 1,129 tags with relevance scores)
- Fetch plot descriptions from TMDB API and auto-extract concepts
- Use genres as pseudo-concepts (weak but zero-cost)

---

## 10. Next Steps

| Priority | Step | What | Purpose |
|----------|------|------|---------|
| High | Add hard negatives | Genre-similar, popular non-interacted movies | More realistic evaluation |
| High | Add tags to ml-1m graph | Use genre-based concepts as proxy tags | Restore GraphRAG benefit on ml-1m |
| Medium | Sequential baselines | SASRec, GRU4Rec | Position relative to SOTA |
| Medium | Richer text for LLM | Plot summaries from TMDB | Give LLM info features don't capture |
| Low | Scale to ml-25m | 33M ratings | Even larger validation |
| Low | Multiple IRL runs | Different seeds, error bars | Statistical significance |

---

## 11. One-Sentence Summary

> We extend PersonaAgent's GraphRAG framework with inverse RL on MovieLens (100K and 1M), showing that IRL's listwise reward learning consistently beats supervised ranking (+6–8% NDCG@10), and combining IRL with listwise LLM re-ranking (α=0.6) yields the best results on both datasets, with the IRL advantage growing larger with more training data.
