"""
Configuration for IRL + PersonaAgent on MovieLens.
All paths, hyperparameters, and constants in one place.
"""

import os

# ──────────────────────────────────────────────
# Dataset selection: "ml-latest-small" or "ml-1m"
# ──────────────────────────────────────────────
DATASET = "ml-1m"  # Change to "ml-latest-small" for original small dataset

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(PROJECT_ROOT), "data", DATASET)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, f"outputs_{DATASET}")

# File names depend on dataset format
if DATASET == "ml-1m":
    RATINGS_FILE = os.path.join(DATA_DIR, "ratings.dat")
    MOVIES_FILE = os.path.join(DATA_DIR, "movies.dat")
    TAGS_FILE = None  # ml-1m has no tags
    DATA_FORMAT = "dat"  # :: delimited, no header
else:
    RATINGS_FILE = os.path.join(DATA_DIR, "ratings.csv")
    MOVIES_FILE = os.path.join(DATA_DIR, "movies.csv")
    TAGS_FILE = os.path.join(DATA_DIR, "tags.csv")
    DATA_FORMAT = "csv"  # comma delimited, with header

# ──────────────────────────────────────────────
# Filtering thresholds (adjusted per dataset)
# ──────────────────────────────────────────────
if DATASET == "ml-1m":
    MIN_USER_RATINGS = 50       # Higher threshold for larger dataset
    MIN_MOVIE_RATINGS = 20
    MAX_TRAIN_STEPS_PER_USER = 100  # Cap trajectory to last N to limit memory
else:
    MIN_USER_RATINGS = 20
    MIN_MOVIE_RATINGS = 10
    MAX_TRAIN_STEPS_PER_USER = None  # No cap for small dataset
POSITIVE_THRESHOLD = 4.0    # Rating >= this is "positive feedback" (expert action)
MIN_POSITIVE_PER_USER = 3   # Need at least 3 positives: 1+ train, 1 valid, 1 test

# ──────────────────────────────────────────────
# Trajectory & candidate construction
# ──────────────────────────────────────────────
NUM_NEGATIVE_CANDIDATES = 99    # Number of negative candidates per positive
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Genre list (MovieLens standard 20 genres)
# ──────────────────────────────────────────────
ALL_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
    "Horror", "IMAX", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western", "(no genres listed)"
]
NUM_GENRES = len(ALL_GENRES)
GENRE_TO_IDX = {g: i for i, g in enumerate(ALL_GENRES)}

# ──────────────────────────────────────────────
# Feature dimensions
# ──────────────────────────────────────────────
# User genre distribution:  NUM_GENRES (20)
# Candidate genre vector:   NUM_GENRES (20)
# Genre match (cosine):     1
# User activity (log):      1
# Movie popularity (log):   1
# Recency (normalized):     1
FEATURE_DIM = NUM_GENRES * 2 + 4  # = 44

# ──────────────────────────────────────────────
# Model hyperparameters
# ──────────────────────────────────────────────
# Supervised baseline
SUPERVISED_LR = 0.01
SUPERVISED_EPOCHS = 100
SUPERVISED_REG = 1.0    # L2 regularization (C parameter for LogisticRegression = 1/reg)

# IRL reward model
IRL_LR = 0.001
IRL_EPOCHS = 20 if DATASET == "ml-1m" else 50  # Fewer epochs for larger dataset
IRL_HIDDEN_DIM = 64     # Hidden dim for MLP reward model (0 = linear model)
IRL_BATCH_SIZE = 64

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────
EVAL_K_VALUES = [5, 10]

# ──────────────────────────────────────────────
# Phase 2: GraphRAG configuration
# ──────────────────────────────────────────────
GRAPHRAG_NUM_FEATURES = 4      # Number of new graph-based features
GRAPHRAG_FEATURE_DIM = FEATURE_DIM + GRAPHRAG_NUM_FEATURES  # 44 + 4 = 48

# User similarity
USER_SIMILARITY_TOP_K = 20     # Number of similar users to consider for community
MIN_TAG_FREQ = 2               # Minimum tag frequency to include as concept node
TFIDF_MAX_FEATURES = 500       # Max features for movie text TF-IDF

# ──────────────────────────────────────────────
# Phase 3: LLM Ranker configuration
# ──────────────────────────────────────────────
# Set your OpenAI API key as an environment variable:
#   Windows:  $env:OPENAI_API_KEY = "sk-..."   (in PowerShell)
#   Or create a file: irl/.env with content:  OPENAI_API_KEY=sk-...
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# LLM model to use
LLM_MODEL = "gpt-5.2"              # Strong model for comparison
LLM_TEMPERATURE = 0.0              # Deterministic output
LLM_MAX_TOKENS = 10                # Only need a single number

# Architecture C: IRL top-K → LLM re-ranks
IRL_TOP_K_FOR_LLM = 10             # IRL narrows to top-10, LLM re-ranks
LLM_RATE_LIMIT_DELAY = 0.1         # Seconds between API calls (avoid rate limit)
LLM_MAX_RETRIES = 3                # Retries per API call on failure

# Cost safeguard
LLM_MAX_SAMPLES = 608 if DATASET == "ml-1m" else None  # Sample 608 test users for ml-1m (same as full ml-latest-small)

# ──────────────────────────────────────────────
# Ensure output directory exists
# ──────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
