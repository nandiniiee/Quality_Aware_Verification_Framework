import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import pyiqa

from retinaface import RetinaFace
from insightface.utils import face_align

# =====================================================
# PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR

OUTPUT_DIR = BASE_DIR / "outputs"

ALIGNED_DIR = OUTPUT_DIR / "aligned"

EMBEDDING_DIR = OUTPUT_DIR / "embeddings"

CSV_DIR = OUTPUT_DIR / "csv"

MODEL_DIR = OUTPUT_DIR / "models"

RESULT_DIR = OUTPUT_DIR / "results"

WEIGHTS_PATH = BASE_DIR / "weights" / "magface_iresnet100.pth"

MAGFACE_REPO = BASE_DIR / "third_party" / "MagFace"


for folder in [
    ALIGNED_DIR,
    EMBEDDING_DIR,
    CSV_DIR,
    MODEL_DIR,
    RESULT_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)


# =====================================================
# DEVICE
# =====================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)


# =====================================================
# LOAD OFFICIAL MAGFACE
# =====================================================


def load_magface():

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"MagFace checkpoint not found: {WEIGHTS_PATH}")

    sys.path.insert(0, str(MAGFACE_REPO))
    sys.path.insert(0, str(MAGFACE_REPO / "inference"))

    from network_inf import builder_inf

    args = SimpleNamespace(
        arch="iresnet100",
        embedding_size=512,
        resume=str(WEIGHTS_PATH),
        cpu_mode=True,
    )

    model = builder_inf(args)

    model = model.to(DEVICE)

    model.eval()

    print("Official MagFace iResNet100 loaded")

    return model


# =====================================================
# FACE DETECTION AND ALIGNMENT
# =====================================================


def align_face(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    faces = RetinaFace.detect_faces(image)

    if not isinstance(faces, dict) or len(faces) == 0:
        return None

    # Select largest detected face

    face = max(
        faces.values(),
        key=lambda x: (
            (x["facial_area"][2] - x["facial_area"][0])
            * (x["facial_area"][3] - x["facial_area"][1])
        ),
    )

    landmarks = face.get("landmarks")

    if not landmarks:
        return None

    # InsightFace alignment expects:
    # left eye, right eye, nose,
    # left mouth, right mouth.

    landmark_points = np.array(
        [
            landmarks["left_eye"],
            landmarks["right_eye"],
            landmarks["nose"],
            landmarks["mouth_left"],
            landmarks["mouth_right"],
        ],
        dtype=np.float32,
    )

    aligned = face_align.norm_crop(
        image,
        landmark=landmark_points,
        image_size=112,
    )

    return aligned


# =====================================================
# MAGFACE EMBEDDING
# =====================================================


def get_embedding(model, aligned_image):

    # Official MagFace inference uses
    # OpenCV BGR images and ToTensor.
    # Therefore, do not convert to RGB.

    image = cv2.resize(
        aligned_image,
        (112, 112),
    )

    image = image.astype(np.float32) / 255.0

    image = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)

    image = image.to(DEVICE)

    with torch.no_grad():

        embedding = model(image)

    embedding = embedding.detach().cpu().numpy().flatten()

    magnitude = float(np.linalg.norm(embedding))

    if not np.isfinite(embedding).all():
        raise ValueError("Non-finite embedding")

    if magnitude == 0:
        raise ValueError("Zero embedding")

    return embedding.astype(np.float32), magnitude


# =====================================================
# MUSIQ
# =====================================================

_musiq_metric = None


def get_quality_score(image_path):

    global _musiq_metric

    if _musiq_metric is None:

        _musiq_metric = pyiqa.create_metric(
            "musiq",
            device=torch.device("cpu"),
        )

    score = _musiq_metric(str(image_path))

    return float(score.detach().cpu().item())
