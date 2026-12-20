"""Central settings for the project. Every other module imports from here."""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
METADATA_CSV = PROCESSED_DIR / "metadata.csv"
CREMA_DIR = ROOT / "data" / "crema_d"  # outside data/raw, because dataset.py scans every wav in raw/
MELS_NPY = PROCESSED_DIR / "mels.npy"  # row i matches row i of metadata.csv
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
FIGURE_DIR = ROOT / "outputs" / "figures"
LOG_DIR = ROOT / "outputs" / "logs"

# Labels (RAVDESS emotion code 01..08 maps to index 0..7)
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
NUM_CLASSES = len(EMOTIONS)

# Speaker-independent split by actor id
TRAIN_ACTORS = list(range(1, 19))
VAL_ACTORS = [19, 20, 21]
TEST_ACTORS = [22, 23, 24]
# CREMA-D actors are 1001 to 1091: the last 10 are test, the 10 before them are val, the rest train
CREMA_VAL_ACTORS = range(1072, 1082)
CREMA_TEST_ACTORS = range(1082, 1092)

# Audio and features
SAMPLE_RATE = 22050
DURATION_S = 3.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_S)
TRIM_TOP_DB = 30
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# Training
SEED = 42
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 60
PATIENCE = 10
