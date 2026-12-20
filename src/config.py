from pathlib import Path

import torch


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
LOG_DIR = OUTPUT_DIR / "logs"
EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
RESULTS_DIR = OUTPUT_DIR / "results"

MODELS_DIR = OUTPUT_DIR / "models"


# Data
DATASET = "FD001"

WINDOW_SIZE = 30
STRIDE = 1

VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

TARGET_COL = "piecewise_rul"  # "raw_rul" or "piecewise_rul"
MAX_RUL = 125


# Sensor selection
VAR_THRESHOLD = 1e-4
MONO_THRESHOLD = 0.2


# Training
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FORCE_RETRAIN = True
USE_SCHEDULER = False
DETERMINISTIC = True


# Model
MODEL_TYPE = "lstm"  # "lstm", "gru", or "cnn_lstm"
MODEL_LIST = ["lstm", "gru", "cnn_lstm"]

HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.3

CONV_CHANNELS = 32  # CNN-LSTM only
KERNEL_SIZE = 3


# Loss
LOSS_TYPE = "weighted_mse"  # "mse", "huber", or "weighted_mse"
LOSS_LIST = ["mse", "huber", "weighted_mse"]

HUBER_DELTA = 5.0

LOW_RUL_THRESHOLD = 30
LOW_RUL_WEIGHT = 5.0


# Decision
DECISION_THRESHOLD = 30
DECISION_ALPHA = 0.8

DECISION_THRESHOLDS = (20, 30, 40, 50)
DECISION_ALPHAS = (0.6, 0.7, 0.8, 0.9)


# Cost
PREVENTIVE_COST = 25.0
FAILURE_COST = 100.0
INSPECTION_COST = 1.0
LOST_LIFE_COST = 0.5

PREVENTIVE_COST_LIST = [25.0]
FAILURE_COST_LIST = [75.0, 100.0, 250.0, 500.0]
INSPECTION_COST_LIST = [1.0]
LOST_LIFE_COST_LIST = [0.25, 0.5, 1.0]


# Experiment mode
RUN_MODE = "single"  # "single", "multiseed", or "full_experiment"

MULTI_SEED_LIST = [1, 7, 13, 21, 42, 55, 67, 77, 88, 99]

FULL_EXPERIMENT_MODELS = ["lstm", "gru", "cnn_lstm"]
FULL_EXPERIMENT_LOSSES = ["mse", "huber", "weighted_mse"]
FULL_EXPERIMENT_SEEDS = MULTI_SEED_LIST.copy()


# Early stopping
PATIENCE = 5
MIN_DELTA = 1e-4


# Uncertainty
MC_DROPOUT_ITERATIONS = 50
TOP_K_UNCERTAIN = 10


# Save options
SAVE_PREDICTIONS = True
SAVE_METRICS = True
SAVE_CONFIG_SNAPSHOT = True
SAVE_SENSOR_STATS = True
SAVE_SENSITIVITY_RESULTS = True
SAVE_COST_RESULTS = True


# Experiment name
if LOSS_TYPE == "weighted_mse":
    EXPERIMENT_NAME = (
        f"{DATASET}_{MODEL_TYPE}_ws{WINDOW_SIZE}_"
        f"{TARGET_COL}_maxrul{MAX_RUL}_{LOSS_TYPE}_"
        f"thr{LOW_RUL_THRESHOLD}_w{LOW_RUL_WEIGHT}_seed{RANDOM_SEED}"
    )
else:
    EXPERIMENT_NAME = (
        f"{DATASET}_{MODEL_TYPE}_ws{WINDOW_SIZE}_"
        f"{TARGET_COL}_maxrul{MAX_RUL}_{LOSS_TYPE}_seed{RANDOM_SEED}"
    )

MODEL_FILENAME = f"{EXPERIMENT_NAME}.pt"
