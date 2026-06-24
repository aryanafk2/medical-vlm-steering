import os
import sys
import numpy as np
import pandas as pd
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

BASE_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files"

SAMPLES = 300


# ====================================
# QUESTION CLASSIFIER
# ====================================

def classify_question(question):

    q = str(question).lower()

    if q.startswith("where"):
        return "LOCALIZATION"

    if q.startswith("is") or q.startswith("are"):
        return "YES_NO"

    if "abnormalities" in q:
        return "MULTI_PATHOLOGY"

    if "what" in q:
        return "ATTRIBUTE"

    return "OTHER"


# ====================================
# BUILD PATH
# ====================================

def build_path(row):

    sid = row["subject_id"]
    stid = row["study_id"]
    did = row["dicom_id"]

    subject = f"p{sid}"
    study = f"s{stid}"

    prefix = subject[:3]

    return os.path.join(
        BASE_PATH,
        prefix,
        subject,
        study,
        f"{did}.dcm"
    )


# ====================================
# LOAD DATA
# ====================================

print("Loading datasets...")

qa_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\medical-cxr-vqa-questions.csv"
)

meta_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\mimic_all.csv"
)

if "dicom_id" in qa_df.columns:
    qa_df = qa_df.drop(columns=["dicom_id"])

merged = qa_df.merge(
    meta_df[["subject_id", "study_id", "dicom_id"]],
    on=["subject_id", "study_id"],
    how="inner"
)

print("Merged:", merged.shape)


# ====================================
# LOAD MODEL
# ====================================

print("Loading BLIP...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model.eval()

print("Model loaded")


# ====================================
# VALID FILES
# ====================================

valid_rows = []

for _, row in merged.iterrows():

    path = build_path(row)

    if os.path.exists(path):
        valid_rows.append(row)

valid_df = pd.DataFrame(valid_rows)

print("Valid:", len(valid_df))


# ====================================
# SAMPLE
# ====================================

sample_df = valid_df.sample(
    min(SAMPLES, len(valid_df)),
    random_state=42
)

print("Selected:", len(sample_df))


# ====================================
# ENTROPY COLLECTION
# ====================================

results = []

for i, row in sample_df.iterrows():

    try:

        path = build_path(row)

        image = dicom_to_pil(path)

        question = str(row["question"])

        qtype = classify_question(question)

        inputs = processor(
            image,
            question,
            return_tensors="pt"
        )

        with torch.no_grad():

            outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                output_attentions=True
            )

        attentions = outputs.attentions

        last_attention = attentions[-1]

        num_heads = last_attention.shape[1]

        head_entropies = []

        for head_idx in range(num_heads):

            head = last_attention[0, head_idx]

            cls_attention = head[0, 1:]

            attention = (
                cls_attention
                .cpu()
                .numpy()
            )

            attention = (
                attention /
                (attention.sum() + 1e-12)
            )

            entropy = -np.sum(
                attention *
                np.log(attention + 1e-12)
            )

            head_entropies.append(entropy)

        mean_entropy = np.mean(
            head_entropies
        )

        results.append({

            "question_type": qtype,

            "entropy": mean_entropy

        })

        print(
            f"{len(results):4d} | "
            f"{qtype:15s} | "
            f"{mean_entropy:.4f}"
        )

    except Exception as e:

        print("ERROR:", e)


# ====================================
# RESULTS
# ====================================

df = pd.DataFrame(results)

print("\n======================")
print("MEAN ENTROPY")
print("======================")

summary = df.groupby(
    "question_type"
)["entropy"].agg(
    ["count", "mean", "std"]
)

print(summary)

summary.to_csv(
    "entropy_by_question_type.csv"
)

print(
    "\nSaved: entropy_by_question_type.csv"
)