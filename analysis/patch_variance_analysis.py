import pickle
import pandas as pd

with open(
    "research_data/patch_bank.pkl",
    "rb"
) as f:
    data = pickle.load(f)

df = pd.DataFrame(data)

print("\n========================")
print("PATCH VARIANCE ANALYSIS")
print("========================\n")

summary = df.groupby(
    "question_type"
)["patch_variance"].agg(
    ["count", "mean", "std", "min", "max"]
)

print(summary)

print("\n")

yesno = df[
    df["question_type"] == "YES_NO"
]["patch_variance"]

localization = df[
    df["question_type"] == "LOCALIZATION"
]["patch_variance"]

print(
    "YES_NO Mean:",
    yesno.mean()
)

print(
    "LOCALIZATION Mean:",
    localization.mean()
)

print(
    "Difference:",
    localization.mean()
    -
    yesno.mean()
)