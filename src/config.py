import os

# =============================================================================
# PROJECT PATHS
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset", "AgentHuman")

TRAIN_DIR = os.path.join(DATASET_DIR, "SeqTrain")

VAL_DIR = os.path.join(DATASET_DIR, "SeqVal")

MODEL_DIR = os.path.join(BASE_DIR, "models")
CHECKPOINT_DIR = os.path.join(MODEL_DIR, "checkpoints")

BEST_MODEL = os.path.join(CHECKPOINT_DIR, "best_model.keras")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
PREDICTION_DIR = os.path.join(OUTPUT_DIR, "predictions")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# =============================================================================
# IMAGE SETTINGS
# =============================================================================

IMAGE_HEIGHT = 88
IMAGE_WIDTH = 200
IMAGE_CHANNELS = 3

INPUT_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS
)

# =============================================================================
# TRAINING
# =============================================================================

BATCH_SIZE = 64

EPOCHS = 40

LEARNING_RATE = 1e-4

VALIDATION_SPLIT = 0.20

RANDOM_STATE = 42

# =============================================================================
# DATASET
# =============================================================================

STEERING_INDEX = 0
THROTTLE_INDEX = 1
BRAKE_INDEX = 2
SPEED_INDEX = 10
COMMAND_INDEX = 24

# =============================================================================
# CREATE DIRECTORIES
# =============================================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(PREDICTION_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)