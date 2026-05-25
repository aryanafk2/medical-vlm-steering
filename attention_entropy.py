
import os
import sys
import torch
import numpy as np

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
# IMAGE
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
# GET ATTENTIONS
# =========================

with torch.no_grad():

    outputs = model.vision_model(
        pixel_values=inputs["pixel_values"],
        output_attentions=True
    )


attentions = outputs.attentions


# =========================
# LAST LAYER
# =========================

last_attention = attentions[-1]

print("Last attention shape:", last_attention.shape)


# =========================
# SELECT HEAD
# =========================

head = last_attention[0, 0]


# =========================
# CLS ATTENTION
# =========================

cls_attention = head[0, 1:]


# =========================
# NORMALIZE
# =========================

attention = cls_attention.cpu().numpy()

attention = attention / attention.sum()


# =========================
# ENTROPY
# =========================

entropy = -np.sum(
    attention * np.log(attention + 1e-12)
)

print("\nAttention Entropy:", entropy)

