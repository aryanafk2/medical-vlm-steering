
import os
import sys
import pandas as pd
import torch

sys.path.append(os.path.abspath("."))

from transformers import (
    BlipProcessor,
    BlipForQuestionAnswering
)

from src.utils.dicom_utils import dicom_to_pil


# =========================
# CONFIG
# =========================

BASE_PATH = r"D:\cxr-aals-project\data\raw\mimic_live\files"

SAMPLES = 20


# =========================
# LOAD CSVs
# =========================

print("Loading datasets...")

qa_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\medical-cxr-vqa-questions.csv"
)

meta_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\mimic_all.csv"
)


# =========================
# CLEAN MERGE
# =========================

if "dicom_id" in qa_df.columns:
    qa_df = qa_df.drop(columns=["dicom_id"])


merged = qa_df.merge(
    meta_df[["subject_id", "study_id", "dicom_id"]],
    on=["subject_id", "study_id"],
    how="inner"
)

print("Merged shape:", merged.shape)


# =========================
# LOAD MODEL
# =========================

print("Loading BLIP model...")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-vqa-base"
)

model = BlipForQuestionAnswering.from_pretrained(
    "Salesforce/blip-vqa-base",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

model.eval()

print("Model loaded")


# =========================
# BUILD PATH
# =========================

def build_path(row):

    sid = row["subject_id"]
    stid = row["study_id"]
    did = row["dicom_id"]

    subject = f"p{sid}"
    study = f"s{stid}"

    prefix = subject[:3]

    path = os.path.join(
        BASE_PATH,
        prefix,
        subject,
        study,
        f"{did}.dcm"
    )

    return path


# =========================
# FILTER VALID FILES
# =========================

print("Filtering valid DICOMs...")

valid_rows = []

for _, row in merged.iterrows():

    path = build_path(row)

    if os.path.exists(path):
        valid_rows.append(row)

valid_df = pd.DataFrame(valid_rows)

print("Valid samples:", len(valid_df))


# =========================
# SAMPLE DATA
# =========================

sample_df = valid_df.sample(
    SAMPLES,
    random_state=42
)


# =========================
# RUN EVALUATION
# =========================

results = []

for idx, row in sample_df.iterrows():

    try:

        path = build_path(row)

        image = dicom_to_pil(path)

        question = row["question"]

        gt = row["answer"]


        inputs = processor(
            image,
            question,
            return_tensors="pt"
        )


        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=10
            )


        pred = processor.decode(
            output[0],
            skip_special_tokens=True
        )


        print("\n====================")
        print("Q:", question)
        print("GT:", gt)
        print("PRED:", pred)


        results.append({

            "question": question,
            "ground_truth": gt,
            "prediction": pred,
            "path": path

        })

    except Exception as e:

        print("ERROR:", e)


# =========================
# SAVE RESULTS
# =========================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "baseline_results.csv",
    index=False
)

print("\nSaved baseline_results.csv")

