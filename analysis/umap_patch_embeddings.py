import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import umap


# ====================================
# LOAD PATCH BANK
# ====================================

with open(
    "research_data/patch_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

print("Total samples:", len(df))


# ====================================
# SELECT GROUPS
# ====================================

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


# ====================================
# BUILD FEATURE MATRIX
# ====================================

embeddings = []
labels = []

for _, row in yesno_correct.iterrows():

    embeddings.append(
        row["mean_patch_embedding"]
    )

    labels.append(
        "YES_NO_CORRECT"
    )

for _, row in localization_failed.iterrows():

    embeddings.append(
        row["mean_patch_embedding"]
    )

    labels.append(
        "LOCALIZATION_FAILED"
    )

X = np.array(embeddings)

print("Feature matrix:", X.shape)


# ====================================
# UMAP
# ====================================

reducer = umap.UMAP(
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    metric="euclidean",
    random_state=42
)

X_umap = reducer.fit_transform(X)

print(
    "UMAP output shape:",
    X_umap.shape
)


# ====================================
# PLOT
# ====================================

labels = np.array(labels)

mask_yesno = (
    labels == "YES_NO_CORRECT"
)

mask_localization = (
    labels == "LOCALIZATION_FAILED"
)

plt.figure(figsize=(10, 8))

plt.scatter(
    X_umap[mask_yesno, 0],
    X_umap[mask_yesno, 1],
    alpha=0.7,
    s=30,
    label="YES_NO Correct"
)

plt.scatter(
    X_umap[mask_localization, 0],
    X_umap[mask_localization, 1],
    alpha=0.7,
    s=30,
    label="Localization Failed"
)

plt.title(
    "UMAP of Mean Patch Embeddings"
)

plt.xlabel("UMAP-1")
plt.ylabel("UMAP-2")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()