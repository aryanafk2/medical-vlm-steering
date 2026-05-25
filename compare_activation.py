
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
# IMAGE PATHS
# =========================

NORMAL_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000898\s50771383\2a280266-c8bae121-54d75383-cac046f4-ca37aa16.dcm"

ABNORMAL_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000764\s57375967\096052b7-d256dc40-453a102b-fa7d01c6-1b22c6b4.dcm"


QUESTION = "Is there any abnormality?"


# =========================
# HELPER FUNCTION
# =========================

def get_activation_map(path):

    image = dicom_to_pil(path)

    inputs = processor(
        image,
        QUESTION,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model.vision_model(
            pixel_values=inputs["pixel_values"]
        )

    features = outputs.last_hidden_state

    patch_features = features[0, 1:, :]

    activation = patch_features.norm(dim=1)

    activation_map = activation.reshape(24, 24)

    return image, activation_map


# =========================
# GENERATE MAPS
# =========================

normal_image, normal_map = get_activation_map(
    NORMAL_PATH
)

abnormal_image, abnormal_map = get_activation_map(
    ABNORMAL_PATH
)


# =========================
# VISUALIZE NORMAL
# =========================

plt.figure(figsize=(8, 8))

plt.imshow(normal_map.cpu().numpy())

plt.title("NORMAL ACTIVATION MAP")

plt.colorbar()

plt.show()


# =========================
# VISUALIZE ABNORMAL
# =========================

plt.figure(figsize=(8, 8))

plt.imshow(abnormal_map.cpu().numpy())

plt.title("ABNORMAL ACTIVATION MAP")

plt.colorbar()

plt.show()

