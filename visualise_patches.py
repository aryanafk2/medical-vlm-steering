
import os
import sys
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath("."))

from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering
)

from src.utils.dicom_utils import dicom_to_pil


# =========================
# LOAD MODEL
# =========================

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model.eval()


# =========================
# LOAD IMAGE
# =========================

path = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000032\s50414267\02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.dcm"

image = dicom_to_pil(path)

question = "Where is the abnormality?"


# =========================
# PROCESS INPUT
# =========================

inputs = processor(
    image,
    question,
    return_tensors="pt"
)


# =========================
# EXTRACT FEATURES
# =========================

with torch.no_grad():

    vision_outputs = model.vision_model(
        pixel_values=inputs["pixel_values"]
    )

features = vision_outputs.last_hidden_state

print("Feature shape:", features.shape)


# =========================
# REMOVE CLS TOKEN
# =========================

patch_features = features[0, 1:, :]

print("Patch features shape:", patch_features.shape)


# =========================
# COMPUTE PATCH ACTIVATION
# =========================

activation = patch_features.norm(dim=1)

print("Activation shape:", activation.shape)


# =========================
# RESHAPE TO GRID
# =========================

activation_map = activation.reshape(24, 24)

print("Activation map shape:", activation_map.shape)


# =========================
# VISUALIZE
# =========================

plt.figure(figsize=(8, 8))

plt.imshow(activation_map.cpu().numpy())

plt.title("Patch Activation Map")

plt.colorbar()

plt.show()

