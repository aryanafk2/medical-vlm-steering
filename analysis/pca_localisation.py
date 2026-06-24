import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA


# ====================================
# LOAD HIDDEN STATE BANK
# ====================================

with open(
    "research_data/hidden_state_bank.pkl",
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
# BUILD EMBEDDING MATRIX
# ====================================

embeddings = []
labels = []

for _, row in yesno_correct.iterrows():

    embeddings.append(
        row["cls_embedding"]
    )

    labels.append(
        "YES_NO_CORRECT"
    )

for _, row in localization_failed.iterrows():

    embeddings.append(
        row["cls_embedding"]
    )

    labels.append(
        "LOCALIZATION_FAILED"
    )

X = np.array(embeddings)

print("Embedding matrix:", X.shape)


# ====================================
# PCA
# ====================================

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(X)

print(
    "Explained variance:",
    pca.explained_variance_ratio_
)


# ====================================
# VISUALIZATION
# ====================================

plt.figure(figsize=(10, 7))

labels = np.array(labels)

mask_yesno = (
    labels == "YES_NO_CORRECT"
)

mask_localization = (
    labels == "LOCALIZATION_FAILED"
)

plt.scatter(
    X_pca[mask_yesno, 0],
    X_pca[mask_yesno, 1],
    alpha=0.6,
    label="YES_NO Correct"
)

plt.scatter(
    X_pca[mask_localization, 0],
    X_pca[mask_localization, 1],
    alpha=0.6,
    label="Localization Failed"
)

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.title(
    "PCA of BLIP CLS Embeddings"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()