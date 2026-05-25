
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
# GET ATTENTION OUTPUTS
# =========================

with torch.no_grad():

    outputs = model.vision_model(
        pixel_values=inputs["pixel_values"],
        output_attentions=True
    )


# =========================
# EXTRACT ATTENTION
# =========================

attentions = outputs.attentions

print("Number of layers:", len(attentions))


# =========================
# LAST LAYER ATTENTION
# =========================

last_attention = attentions[-1]

print("Last attention shape:", last_attention.shape)


# Shape:
# [batch, heads, tokens, tokens]


# =========================
# SELECT ONE HEAD
# =========================

head = last_attention[0, 0]

print("Single head shape:", head.shape)


# =========================
# CLS TOKEN ATTENTION
# =========================

cls_attention = head[0, 1:]

print("CLS attention shape:", cls_attention.shape)


# =========================
# RESHAPE TO PATCH GRID
# =========================

attention_map = cls_attention.reshape(24, 24)


# =========================
# VISUALIZE
# =========================

plt.figure(figsize=(8, 8))

plt.imshow(attention_map.cpu().numpy())

plt.title("CLS Attention Map")

plt.colorbar()

plt.show()

