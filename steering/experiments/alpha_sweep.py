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

SAMPLES = 50

ALPHAS = [
    0.0,
    2.0,
    5.0,
    10.0
]


# ====================================
# LOAD DATA
# ====================================

qa_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\medical-cxr-vqa-questions.csv"
)

meta_df = pd.read_csv(
    r"D:\cxr-aals-project\data\raw\mimic_all.csv"
)

if "dicom_id" in qa_df.columns:
    qa_df = qa_df.drop(
        columns=["dicom_id"]
    )

merged = qa_df.merge(
    meta_df[
        [
            "subject_id",
            "study_id",
            "dicom_id"
        ]
    ],
    on=[
        "subject_id",
        "study_id"
    ],
    how="inner"
)


# ====================================
# QUESTION TYPE
# ====================================

def classify_question(question):

    q = str(question).lower()

    if "where" in q:
        return "LOCALIZATION"

    return "OTHER"


merged["question_type"] = merged[
    "question"
].apply(classify_question)

loc_df = merged[
    merged["question_type"]
    ==
    "LOCALIZATION"
].copy()


# ====================================
# PATH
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


valid_rows = []

for _, row in loc_df.iterrows():

    path = build_path(row)

    if os.path.exists(path):

        valid_rows.append(row)

valid_df = pd.DataFrame(valid_rows)

sample_df = valid_df.sample(
    min(SAMPLES, len(valid_df)),
    random_state=42
)

print(
    "Localization Samples:",
    len(sample_df)
)


# ====================================
# LOAD STEERING VECTOR
# ====================================

patch_direction = np.load(
    "steering/vectors/patch_direction.npy"
)

patch_direction = torch.tensor(
    patch_direction,
    dtype=torch.float32
)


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

original_forward = model.vision_model.forward


# ====================================
# EVALUATION
# ====================================

results = []

for alpha in ALPHAS:

    print("\n===================")
    print("ALPHA", alpha)
    print("===================")

    def steered_forward(*args, **kwargs):

        outputs = original_forward(
            *args,
            **kwargs
        )

        hidden = outputs.last_hidden_state.clone()

        hidden[:,1:,:] += (
            alpha *
            patch_direction.view(
                1,
                1,
                -1
            )
        )

        outputs.last_hidden_state = hidden

        return outputs

    model.vision_model.forward = steered_forward

    correct = 0
    total = 0

    for _, row in sample_df.iterrows():

        try:

            image = dicom_to_pil(
                build_path(row)
            )

            question = row["question"]

            gt = str(
                row["answer"]
            ).strip().lower()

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

            pred = pred.strip().lower()

            if pred == gt:

                correct += 1

            total += 1

        except Exception:

            pass

    acc = (
        correct / total
        if total > 0
        else 0
    )

    print(
        f"Accuracy: {acc:.4f}"
    )

    results.append({

        "alpha": alpha,
        "accuracy": acc,
        "correct": correct,
        "total": total

    })


# ====================================
# SAVE
# ====================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    "steering_alpha_results.csv",
    index=False
)

print(
    "\nSaved:"
)

print(
    "steering_alpha_results.csv"
)

model.vision_model.forward = original_forward