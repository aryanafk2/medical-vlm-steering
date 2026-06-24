import os
import sys
import pickle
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

SAMPLES = 1000

OUTPUT_FILE = "research_data/hidden_state_bank.pkl"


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

print("Merged shape:", merged.shape)


# ====================================
# LOAD MODEL
# ====================================

print("Loading BLIP...")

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


# ====================================
# BUILD DICOM PATH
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
# VALID FILES
# ====================================

print("Filtering DICOM files...")

valid_rows = []

for _, row in merged.iterrows():

    path = build_path(row)

    if os.path.exists(path):
        valid_rows.append(row)

valid_df = pd.DataFrame(valid_rows)

print("Valid samples:", len(valid_df))


# ====================================
# SAMPLE
# ====================================

sample_df = valid_df.sample(
    min(SAMPLES, len(valid_df)),
    random_state=42
)

print("Selected:", len(sample_df))


# ====================================
# BUILD HIDDEN STATE BANK
# ====================================

hidden_state_bank = []

for idx, row in sample_df.iterrows():

    try:

        path = build_path(row)

        image = dicom_to_pil(path)

        question = str(row["question"])
        ground_truth = str(row["answer"])

        inputs = processor(
            image,
            question,
            return_tensors="pt"
        )

        # --------------------------------
        # Extract vision embeddings
        # --------------------------------

        with torch.no_grad():

            vision_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"],
                output_hidden_states=True
            )

        features = vision_outputs.last_hidden_state

        cls_embedding = (
            features[0, 0, :]
            .cpu()
            .numpy()
        )

        # --------------------------------
        # Generate answer
        # --------------------------------

        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=10
            )

        prediction = processor.decode(
            output[0],
            skip_special_tokens=True
        )

        correct = (
            prediction.strip().lower()
            ==
            ground_truth.strip().lower()
        )

        question_type = classify_question(
            question
        )

        hidden_state_bank.append({

            "question": question,

            "question_type": question_type,

            "ground_truth": ground_truth,

            "prediction": prediction,

            "correct": correct,

            "cls_embedding": cls_embedding

        })

        print(
            f"[{len(hidden_state_bank)}] "
            f"{question_type} | "
            f"{correct}"
        )

    except Exception as e:

        print("ERROR:", e)


# ====================================
# SAVE
# ====================================

os.makedirs(
    "research_data",
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "wb"
) as f:

    pickle.dump(
        hidden_state_bank,
        f
    )

print("\nSaved:")
print(OUTPUT_FILE)

print(
    "Samples:",
    len(hidden_state_bank)
)