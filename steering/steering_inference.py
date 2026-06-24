import os
import sys
import numpy as np
import torch

sys.path.append(os.path.abspath("."))

from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering
)

from src.utils.dicom_utils import dicom_to_pil


# ====================================
# CONFIG
# ====================================

IMAGE_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000032\s50414267\02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.dcm"

QUESTION = "Where is the abnormality?"

ALPHAS = [0.0, 0.5, 1.0, 2.0]


# ====================================
# LOAD MODEL
# ====================================

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model.eval()


# ====================================
# LOAD STEERING VECTOR
# ====================================

direction = np.load(
    "steering/localization_direction.npy"
)

direction = torch.tensor(
    direction,
    dtype=torch.float32
)

print(
    "Direction norm:",
    torch.norm(direction).item()
)


# ====================================
# LOAD IMAGE
# ====================================

image = dicom_to_pil(
    IMAGE_PATH
)

inputs = processor(
    image,
    QUESTION,
    return_tensors="pt"
)


# ====================================
# EXTRACT EMBEDDINGS
# ====================================

with torch.no_grad():

    vision_outputs = model.vision_model(
        pixel_values=inputs["pixel_values"],
        output_hidden_states=True
    )

features = vision_outputs.last_hidden_state

print(
    "Vision features:",
    features.shape
)

# CLS token

cls_embedding = features[0, 0, :]

print(
    "CLS shape:",
    cls_embedding.shape
)


# ====================================
# STEERING EXPERIMENT
# ====================================

for alpha in ALPHAS:

    steered_cls = (
        cls_embedding
        +
        alpha * direction
    )

    delta_norm = torch.norm(
        steered_cls - cls_embedding
    ).item()

    cosine = torch.nn.functional.cosine_similarity(
        cls_embedding.unsqueeze(0),
        steered_cls.unsqueeze(0)
    ).item()

    print("\n====================")
    print("ALPHA:", alpha)
    print("Shift Norm:", delta_norm)
    print("Cosine Similarity:", cosine)