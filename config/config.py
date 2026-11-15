"""Centralized configuration for food recognition and nutrition tracking."""

from pathlib import Path
import torch

PROJECT_NAME = "AI-Based Food Recognition and Personalized Nutrition Tracking System"
CURRENT_PHASE = "Phase 1: Project Setup & Health Check"

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"
TRAIN_MANIFEST_PATH = MANIFESTS_DIR / "train_manifest.csv"
VAL_MANIFEST_PATH = MANIFESTS_DIR / "val_manifest.csv"
TEST_MANIFEST_PATH = MANIFESTS_DIR / "test_manifest.csv"
CLASSES_JSON_PATH = DATA_DIR / "classes.json"
CLASS_INDICES_PATH = DATA_DIR / "class_indices.json"
NUTRITION_DATABASE_PATH = DATA_DIR / "nutrition_database.csv"
MEAL_LOG_PATH = DATA_DIR / "meal_log.csv"
USER_PROFILE_PATH = DATA_DIR / "user_profile.json"

# Phase 4: Model Architecture & Training Configuration (PyTorch)
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (3, 224, 224)
NUM_CLASSES = 23
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.2
RANDOM_SEED = 42
MAX_EPOCHS = 20
STAGE_A_EPOCHS = 15
STAGE_B_EPOCHS = 15
STAGE_A_LR = 1e-4
STAGE_B_LR = 1e-5
EARLY_STOPPING_PATIENCE = 4
FINE_TUNE_START_BLOCK = 14
NUM_WORKERS = 2
STAGE_A_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "stage_a_best.pth"
STAGE_B_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "stage_b_best.pth"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"
TRAINING_SUMMARY_PATH = PROJECT_ROOT / "models" / "training_summary.json"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "mobilenetv2_food_classifier.pth"

# Phase 5: Evaluation Paths
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "models" / "test_predictions.csv"
PER_CLASS_METRICS_PATH = PROJECT_ROOT / "models" / "per_class_metrics.json"
CONFUSION_MATRIX_PATH = PROJECT_ROOT / "models" / "confusion_matrix.json"
ERROR_ANALYSIS_PATH = PROJECT_ROOT / "models" / "error_analysis.json"
EVALUATION_SUMMARY_PATH = PROJECT_ROOT / "models" / "evaluation_summary.json"

# Phase 7.2: User Feedback and Developer Moderation Paths
FEEDBACK_DIR = DATA_DIR / "feedback"
FEEDBACK_PENDING_DIR = FEEDBACK_DIR / "pending"
FEEDBACK_PENDING_IMAGES_DIR = FEEDBACK_PENDING_DIR / "images"
FEEDBACK_PENDING_REGISTRY = FEEDBACK_PENDING_DIR / "pending_submissions.json"

FEEDBACK_APPROVED_DIR = FEEDBACK_DIR / "approved"
FEEDBACK_APPROVED_IMAGES_DIR = FEEDBACK_APPROVED_DIR / "images"
FEEDBACK_APPROVED_MANIFEST = FEEDBACK_APPROVED_DIR / "approved_manifest.csv"

MAX_FEEDBACK_IMAGE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_FEEDBACK_IMAGE_DIMENSION = 1024  # max width/height in px
PENDING_SUBMISSION_MAX_AGE_DAYS = 60

# Phase 7.3: DINOv2 Image Verification Paths & Thresholds
REFERENCE_CACHE_DIR = DATA_DIR / "reference_cache"
REFERENCE_EMBEDDINGS_PATH = REFERENCE_CACHE_DIR / "dinov2_reference_embeddings.npz"
CALIBRATION_REPORT_PATH = (
    PROJECT_ROOT / "experiments" / "phase7_similarity" / "verifier_calibration_report.json"
)

DINOV2_MODEL_NAME = "dinov2_vits14"
DINOV2_EMBEDDING_DIM = 384
DINOV2_EMBED_DIM = 384
DINO_EMBEDDING_DIM = 384
DINOV2_TARGET_REFS_PER_CLASS = 20
DINOV2_MIN_REFERENCES = 3

# Configurable verifier thresholds (calibrated conservatively on validation data)
DINOV2_TAU_MATCH = 0.62
DINOV2_TAU_MISMATCH = 0.47

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
