"""Central configuration for the Credit Card Fraud Detection system."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
WEB_DIR = PROJECT_ROOT / "web"

DEFAULT_DATASET_PATH = DATA_DIR / "creditcard_synthetic.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "fraud_model.joblib"
METRICS_ARTIFACT_PATH = MODELS_DIR / "metrics.json"

RANDOM_SEED = 42
TEST_SIZE = 0.20

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET_COLUMN = "Class"

# Risk tier cutoffs relative to the tuned binary threshold
MEDIUM_RISK_MIN = 0.25
