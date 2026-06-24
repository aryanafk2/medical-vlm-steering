import pickle
import numpy as np
import pandas as pd


with open(
    "research_data/hidden_state_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

direction = np.load(
    "steering/localization_direction.npy"
)


def cosine(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a)
        * np.linalg.norm(b)
        + 1e-12
    )


scores = []

for idx, row in df.iterrows():

    score = cosine(
        row["cls_embedding"],
        direction
    )

    scores.append(score)

df["direction_score"] = scores

top = df.sort_values(
    "direction_score",
    ascending=False
).head(20)

print(
    top[
        [
            "question_type",
            "correct",
            "direction_score",
            "question",
            "prediction",
            "ground_truth"
        ]
    ]
)