import pickle
import numpy as np
import pandas as pd


with open(
    "research_data/patch_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

direction = np.load(
    "steering/patch_direction.npy"
)


def cosine(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a)
        *
        np.linalg.norm(b)
        +
        1e-12
    )


yesno_correct = df[
    (df["question_type"] == "YES_NO")
    &
    (df["correct"] == True)
]

localization_failed = df[
    (df["question_type"] == "LOCALIZATION")
    &
    (df["correct"] == False)
]

yes_scores = []

for emb in yesno_correct[
    "mean_patch_embedding"
]:

    yes_scores.append(
        cosine(
            emb,
            direction
        )
    )

loc_scores = []

for emb in localization_failed[
    "mean_patch_embedding"
]:

    loc_scores.append(
        cosine(
            emb,
            direction
        )
    )

print("\nYES_NO")

print(
    np.mean(yes_scores),
    np.std(yes_scores)
)

print("\nLOCALIZATION")

print(
    np.mean(loc_scores),
    np.std(loc_scores)
)

print("\nDifference")

print(
    np.mean(loc_scores)
    -
    np.mean(yes_scores)
)