from src.data.loader import load_dataframes
from src.utils.dicom_utils import dicom_to_pil

import os
import matplotlib.pyplot as plt


BASE = "data/raw/mimic_live/files"


def build_path(row):

    sid = row["subject_id"]
    stid = row["study_id"]
    did = row["dicom_id"]

    subject = f"p{sid}"
    study = f"s{stid}"

    prefix = subject[:3]

    return os.path.join(
        BASE,
        prefix,
        subject,
        study,
        f"{did}.dcm"
    )


df = load_dataframes()

print("Total rows:", len(df))

for _, row in df.iterrows():

    path = build_path(row)

    if os.path.exists(path):

        print("FOUND:", path)

        image = dicom_to_pil(path)

        plt.imshow(image)
        plt.title("DICOM TEST")
        plt.axis("off")

        plt.show()

        break