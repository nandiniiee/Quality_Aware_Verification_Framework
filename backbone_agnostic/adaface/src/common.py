
from pathlib import Path

# --------------------------------------------------
# Project paths
# --------------------------------------------------

ADA_DIR = Path(__file__).resolve().parent.parent
BACKBONE_ROOT = ADA_DIR.parent

MAGFACE_ALIGNED_ROOT = (
    BACKBONE_ROOT / "magface" / "outputs" / "aligned"
)

ADA_REPO = ADA_DIR / "third_party" / "adaface"
CHECKPOINT_PATH = ADA_DIR / "weights" / "adaface_r100_ms1mv2.ckpt"

OUTPUT_DIR = ADA_DIR / "outputs"
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"
ALIGNED_OUTPUT_DIR = OUTPUT_DIR / "aligned"
FEATURES_DIR = OUTPUT_DIR / "features"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
LOGS_DIR = OUTPUT_DIR / "logs"

# --------------------------------------------------
# Create output directories if needed
# --------------------------------------------------

for directory in [
    EMBEDDINGS_DIR,
    ALIGNED_OUTPUT_DIR,
    FEATURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    LOGS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Dataset settings
# --------------------------------------------------

SPLITS = ["train", "test", "unknown"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

EMBEDDING_DIM = 512
IMAGE_SIZE = 112

print("AdaFace directory:", ADA_DIR)
print("MagFace aligned images:", MAGFACE_ALIGNED_ROOT)
print("AdaFace repository:", ADA_REPO)
print("Checkpoint:", CHECKPOINT_PATH)
print("Output directory:", OUTPUT_DIR)
