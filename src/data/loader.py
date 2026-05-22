import pandas as pd
import os


BASE_PATH = "data/raw"


def load_dataframes():

    qa_path = os.path.join(
        BASE_PATH,
        "medical-cxr-vqa-questions.csv"
    )

    meta_path = os.path.join(
        BASE_PATH,
        "mimic_all.csv"
    )

    qa_df = pd.read_csv(qa_path)
    meta_df = pd.read_csv(meta_path)

    # avoid duplicate dicom_id
    if "dicom_id" in qa_df.columns:
        qa_df = qa_df.drop(columns=["dicom_id"])

    merged = qa_df.merge(
        meta_df[["subject_id", "study_id", "dicom_id"]],
        on=["subject_id", "study_id"],
        how="inner"
    )

    return merged