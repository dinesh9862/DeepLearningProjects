from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "MNIST"


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64
TRAIN_SIZE = 55000
VALIDATION_SIZE = 5000


INPUT_SIZE = 784
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 64
NUM_CLASSES = 10


EPOCHS = 5
LEARNING_RATES = [0.1, 0.01, 0.001]

RANDOM_SEED = 42
DATA_SHUFFLE_SEED = 123