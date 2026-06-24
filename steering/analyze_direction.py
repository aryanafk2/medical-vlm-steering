import pickle
import numpy as np
import pandas as pd


# =========================
# LOAD DATA
# =========================

with open(
    "research_data/hidden_state_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

direction = np.load(
    "steering/localization_direction.npy"
)

print("Direction Shape:", direction.shape)

print(
    "Direction Norm:",
    np.linalg.norm(direction)
)


# =========================
# TOP CHANGED DIMENSIONS
# =========================

abs_direction = np.abs(direction)

top_idx = np.argsort(
    abs_direction
)[::-1][:20]

print("\n========================")
print("TOP 20 DIMENSIONS")
print("========================")

for i in top_idx:

    print(
        f"Dim {i:3d} : "
        f"{direction[i]: .6f}"
    )


# =========================
# COSINE SIMILARITY
# =========================

def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a)
        *
        np.linalg.norm(b)
        +
        1e-12
    )


# =========================
# YES/NO CORRECT
# =========================

yesno_correct = df[
    (df["question_type"] == "YES_NO")
    &
    (df["correct"] == True)
]

yesno_scores = []

for emb in yesno_correct[
    "cls_embedding"
]:

    score = cosine_similarity(
        emb,
        direction
    )

    yesno_scores.append(score)


# =========================
# LOCALIZATION FAILED
# =========================

localization_failed = df[
    (df["question_type"] == "LOCALIZATION")
    &
    (df["correct"] == False)
]

localization_scores = []

for emb in localization_failed[
    "cls_embedding"
]:

    score = cosine_similarity(
        emb,
        direction
    )

    localization_scores.append(score)


# =========================
# RESULTS
# =========================

print("\n========================")
print("COSINE SIMILARITY")
print("========================")

print(
    "\nYES_NO Correct"
)

print(
    "Mean:",
    np.mean(yesno_scores)
)

print(
    "Std:",
    np.std(yesno_scores)
)

print(
    "\nLOCALIZATION Failed"
)

print(
    "Mean:",
    np.mean(localization_scores)
)

print(
    "Std:",
    np.std(localization_scores)
)

print(
    "\nDifference:"
)

print(
    np.mean(localization_scores)
    -
    np.mean(yesno_scores)
)