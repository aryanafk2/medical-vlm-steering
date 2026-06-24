import pickle
import numpy as np
import pandas as pd


# =========================
# LOAD HIDDEN STATE BANK
# =========================

with open(
    "research_data/hidden_state_bank.pkl",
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
    yesno_correct["cls_embedding"].tolist()
)

localization_embeddings = np.array(
    localization_failed["cls_embedding"].tolist()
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

direction = (
    localization_mean
    -
    yesno_mean
)

norm = np.linalg.norm(
    direction
)

print(
    "\nDirection norm:",
    norm
)


# =========================
# SAVE
# =========================

np.save(
    "steering/localization_direction.npy",
    direction
)

print(
    "\nSaved:"
)

print(
    "steering/localization_direction.npy"
)