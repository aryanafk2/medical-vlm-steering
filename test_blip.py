
print("Starting script...")

import os
import sys
import torch

# reduce CPU overload
torch.set_num_threads(1)

# allow src imports
sys.path.append(os.path.abspath("."))

from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering
)

from src.utils.dicom_utils import dicom_to_pil


# =========================
# LOAD MODEL
# =========================

print("Loading processor...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

print("Processor loaded")


print("Loading model...")

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.eval()

print("Model loaded")


# =========================
# LOAD IMAGE
# =========================

path = r"D:\cxr-aals-project\data\raw\mimic_live\files\p10\p10000032\s50414267\02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.dcm"

print("Loading image...")

image = dicom_to_pil(path)

print("Image loaded")


# =========================
# QUESTION
# =========================

question = "Where is the abnormality?"

print("Question:", question)


# =========================
# PROCESS INPUT
# =========================

print("Processing input...")

inputs = processor(
    image,
    question,
    return_tensors="pt"
)


# =========================
# RUN INFERENCE
# =========================

print("Running model...")

with torch.no_grad():

    output = model.generate(
        **inputs,
        max_new_tokens=10
    )


# =========================
# DECODE OUTPUT
# =========================

print("Decoding answer...")

answer = processor.decode(
    output[0],
    skip_special_tokens=True
)


# =========================
# FINAL RESULT
# =========================

print("\n====================")
print("FINAL RESULT")
print("====================")

print("Question:", question)
print("Answer:", answer)


# =========================
# FEATURE EXTRACTION
# =========================

print("\nExtracting vision features...")

with torch.no_grad():

    vision_outputs = model.vision_model(
        pixel_values=inputs["pixel_values"]
    )

features = vision_outputs.last_hidden_state


# =========================
# FEATURE INFO
# =========================

print("\n====================")
print("FEATURE INFORMATION")
print("====================")

print("Feature shape:", features.shape)

print("\nMeaning:")
print("- Batch size")
print("- Number of image patches/tokens")
print("- Embedding dimension")

