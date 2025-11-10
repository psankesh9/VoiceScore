"""
Configuration file for Character Importance Classifier

This file contains all hyperparameters, paths, and settings for training
a BERT-based character importance predictor from scratch.
"""

from pathlib import Path
import torch

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base directory for classifier
CLASSIFIER_BASE_DIR = Path(__file__).parent
PROJECT_ROOT = CLASSIFIER_BASE_DIR.parent

# Data directories
DATA_DIR = CLASSIFIER_BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LABELED_DATA_DIR = DATA_DIR / "labeled"

# Model directories
MODEL_DIR = CLASSIFIER_BASE_DIR / "models"
CHECKPOINTS_DIR = MODEL_DIR / "checkpoints"
BEST_MODEL_DIR = MODEL_DIR / "best_model"

# Output directories
OUTPUT_DIR = CLASSIFIER_BASE_DIR / "outputs"
LOGS_DIR = OUTPUT_DIR / "logs"
RESULTS_DIR = OUTPUT_DIR / "results"
PLOTS_DIR = OUTPUT_DIR / "plots"

# Experiment tracking
EXPERIMENT_DIR = OUTPUT_DIR / "experiments"

# Create all directories
for dir_path in [
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, LABELED_DATA_DIR,
    MODEL_DIR, CHECKPOINTS_DIR, BEST_MODEL_DIR,
    OUTPUT_DIR, LOGS_DIR, RESULTS_DIR, PLOTS_DIR, EXPERIMENT_DIR
]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Model architecture
MODEL_NAME = "bert-base-uncased"  # Base model from HuggingFace
# Alternatives: "roberta-base", "distilbert-base-uncased", "albert-base-v2"

MAX_LENGTH = 512  # Maximum sequence length for BERT
HIDDEN_SIZE = 768  # BERT hidden size
NUM_LABELS = 3  # Low, Medium, High importance (classification)
# Can also do regression with NUM_LABELS = 1

DROPOUT_RATE = 0.1
USE_POOLER = False  # Use CLS token pooler or mean pooling

# Output type
TASK_TYPE = "classification"  # "classification" or "regression"
CLASS_NAMES = ["Low", "Medium", "High"]

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Training hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 10
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

# Optimizer and scheduler
OPTIMIZER = "adamw"  # "adamw", "adam", "sgd"
SCHEDULER = "linear"  # "linear", "cosine", "constant"

# Early stopping
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_DELTA = 0.001

# Mixed precision training
USE_AMP = True  # Automatic Mixed Precision (faster training)

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4  # DataLoader workers

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Data augmentation
USE_AUGMENTATION = True
AUGMENTATION_PROB = 0.3

# Class balancing
USE_CLASS_WEIGHTS = True  # Weight loss by inverse class frequency
OVERSAMPLE_MINORITY = False  # Oversample minority classes

# Feature configuration
FEATURES = [
    "mention_count",          # Number of times character is mentioned
    "recency",                # How recently character appeared
    "num_relationships",      # Number of relationships with other characters
    "dialogue_count",         # Number of dialogue lines
    "context_length",         # Length of character's context
    "sentence_position",      # Position in story (early/mid/late)
    "gender_confidence",      # Confidence in gender inference
    "has_description",        # Whether character has description
]

# Text features
USE_TEXT_FEATURES = True  # Use character context as text input
CONTEXT_WINDOW = 5  # Number of sentences around character mention

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

# Metrics to track
METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "confusion_matrix",
    "roc_auc",  # For binary/multi-class
]

# Statistical tests
RUN_STATISTICAL_TESTS = True
SIGNIFICANCE_LEVEL = 0.05
NUM_BOOTSTRAP_SAMPLES = 1000

# Ablation study configuration
RUN_ABLATION = True
ABLATION_FEATURES = [
    "all_features",
    "text_only",
    "numeric_only",
    "no_mention_count",
    "no_relationships",
]

# ============================================================================
# EXPERIMENT TRACKING
# ============================================================================

# Logging
USE_TENSORBOARD = True
USE_WANDB = False  # Set to True if you have wandb account

# Wandb configuration (if USE_WANDB = True)
WANDB_PROJECT = "character-importance-classifier"
WANDB_ENTITY = None  # Your wandb username
WANDB_RUN_NAME = None  # Auto-generated if None

# Checkpointing
SAVE_EVERY_N_EPOCHS = 1
SAVE_BEST_ONLY = True
METRIC_FOR_BEST_MODEL = "val_f1_score"  # Metric to maximize

# ============================================================================
# DATA LABELING CONFIGURATION
# ============================================================================

# Automatic labeling thresholds (for data_collector.py)
IMPORTANCE_THRESHOLDS = {
    "low": 0.0,      # importance_score < 0.33
    "medium": 0.33,  # 0.33 <= importance_score < 0.67
    "high": 0.67,    # importance_score >= 0.67
}

# Minimum requirements for labeling
MIN_MENTIONS_FOR_LABELING = 2  # Ignore characters with < 2 mentions
MIN_CONTEXT_LENGTH = 50  # Minimum character count in context

# Data collection settings
NUM_NOVELS_TO_COLLECT = 10  # Number of novels to process
URLS_PER_NOVEL = 3  # Number of chapters per novel

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================

# Inference settings
INFERENCE_BATCH_SIZE = 32
INFERENCE_THRESHOLD = 0.5  # Confidence threshold (for binary)

# Output format
SAVE_PREDICTIONS = True
SAVE_PROBABILITIES = True
SAVE_EXPLANATIONS = True  # Save feature importance

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_path(epoch: int = None, best: bool = False) -> Path:
    """Get path to model checkpoint"""
    if best:
        return BEST_MODEL_DIR / "best_model.pt"
    elif epoch is not None:
        return CHECKPOINTS_DIR / f"checkpoint_epoch_{epoch}.pt"
    else:
        return CHECKPOINTS_DIR / "latest_checkpoint.pt"

def get_experiment_name(ablation: str = None) -> str:
    """Generate experiment name"""
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if ablation:
        return f"exp_{ablation}_{timestamp}"
    return f"exp_{timestamp}"

def print_config():
    """Print configuration summary"""
    print("=" * 80)
    print("CHARACTER IMPORTANCE CLASSIFIER - CONFIGURATION")
    print("=" * 80)
    print(f"\nMODEL:")
    print(f"  Base Model: {MODEL_NAME}")
    print(f"  Task Type: {TASK_TYPE}")
    print(f"  Num Labels: {NUM_LABELS}")
    print(f"\nTRAINING:")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Device: {DEVICE}")
    print(f"\nDATA:")
    print(f"  Train/Val/Test: {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")
    print(f"  Features: {len(FEATURES)}")
    print(f"\nOUTPUT:")
    print(f"  Model Dir: {MODEL_DIR}")
    print(f"  Results Dir: {RESULTS_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    print_config()
