print("starting script")
import torch
torch.set_num_threads(1)
import sys
import os
sys.path.append(os.path.abspath("."))


from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

from src.utils.dicom_utils import dicom_to_pil

print("Loading processor...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
print("Processor loaded")

print("Loading model (low memory)...")
model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.eval()
print("Model loaded")
# ===== LOAD IMAGE =====
path = r"E:\cxr-aals-project\data\raw\mimic_live\p10\p10000032\s50414267\02aa804e-bde0afdd-112c0b34-7bc16630-4e384014.dcm"
print("Loading image...")
image = dicom_to_pil(path)
print("Image loaded")
# ===== SAMPLE QUESTION =====
question = "Where is the abnormality?"
print("Processing input...")
# ===== PROCESS INPUT =====
inputs = processor(image, question, return_tensors="pt")
print("Running model...")
# ===== PREDICT =====
with torch.no_grad():
    out = model.generate(**inputs)
print("Decoding...")
answer = processor.decode(out[0], skip_special_tokens=True)
print("\nRESULT:")
print("\nQuestion:", question)
print("Answer:", answer)