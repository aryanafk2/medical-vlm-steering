import pickle
import numpy as np
import pandas as pd


# =========================
# LOAD PATCH BANK
# =========================

with open(
    "research_data/patch_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

print("Total samples:", len(df))


# =========================
# SELECT GROUPS
# =========================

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

print(
    "YES_NO Correct:",
    len(yesno_correct)
)

print(
    "LOCALIZATION Failed:",
    len(localization_failed)
)


# =========================
# BUILD MATRICES
# =========================

yesno_embeddings = np.array(
    yesno_correct[
        "mean_patch_embedding"
    ].tolist()
)

localization_embeddings = np.array(
    localization_failed[
        "mean_patch_embedding"
    ].tolist()
)

print(
    "YES_NO shape:",
    yesno_embeddings.shape
)

print(
    "LOCALIZATION shape:",
    localization_embeddings.shape
)


# =========================
# COMPUTE DIRECTION
# =========================

yesno_mean = np.mean(
    yesno_embeddings,
    axis=0
)

localization_mean = np.mean(
    localization_embeddings,
    axis=0
)

patch_direction = (
    localization_mean
    -
    yesno_mean
)

norm = np.linalg.norm(
    patch_direction
)

print(
    "\nPatch Direction Norm:",
    norm
)


# =========================
# TOP DIMENSIONS
# =========================

abs_direction = np.abs(
    patch_direction
)

top_idx = np.argsort(
    abs_direction
)[::-1][:20]

print("\n========================")
print("TOP 20 DIMENSIONS")
print("========================")

for i in top_idx:

    print(
        f"Dim {i:3d} : "
        f"{patch_direction[i]: .6f}"
    )


# =========================
# SAVE
# =========================

np.save(
    "steering/patch_direction.npy",
    patch_direction
)

print(
    "\nSaved:"
)

print(
    "steering/patch_direction.npy"
)