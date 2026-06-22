import pandas as pd

files = [
    "data/train.txt",
    "data/test.txt",
    "data/val.txt"
]

dfs = []

for file in files:
    df = pd.read_csv(
        file,
        sep=";",
        names=["text", "emotion"]
    )
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nEmotions:")
print(data["emotion"].value_counts())

data.to_csv(
    "data/emotion_dataset.csv",
    index=False
)

print("\nemotion_dataset.csv created successfully!")