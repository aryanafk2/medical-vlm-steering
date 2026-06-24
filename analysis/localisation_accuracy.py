import pickle
import pandas as pd

with open(
    "research_data/hidden_state_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

print("\nOverall Accuracy")
print(df["correct"].mean())

print("\nAccuracy By Question Type")

for qtype in sorted(df["question_type"].unique()):

    subset = df[
        df["question_type"] == qtype
    ]

    acc = subset["correct"].mean()

    print(
        f"{qtype:<20}"
        f"{len(subset):>5} samples   "
        f"{acc:.3f}"
    )