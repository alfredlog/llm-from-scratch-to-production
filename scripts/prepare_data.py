import string
from pathlib import Path

import pandas as pd

df = pd.read_parquet(
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.sw/train-00000-of-00001.parquet"
)


# Delete the empty value
df = df.dropna(subset=["text"])

# Delete useless space at the end of the text
df["text"] = df["text"].str.strip()

# Delete short text
df = df[df["text"].str.len() >= 80]

# Delete duplicates
df = df.drop_duplicates(subset=["text"])

# Reset the Index
df = df.reset_index(drop=True)


# Remove rare characters while preserving lowercase letters, numbers,
# punctuation, and whitespace to reduce noise and vocabulary size.

text = " ".join(df["text"])


protected_chars = set(string.ascii_lowercase + string.digits + ".,!?;:'\"()-" + " \n")

char_counts = pd.Series(list(text)).value_counts()
for threshold in [10, 50, 80, 100, 200, 500, 1000]:
    remaining = (char_counts >= threshold).sum()

    print(f"Threshold: {threshold}, vocabulary: {remaining}")
rare_chars = char_counts[char_counts < 1000]

chars_to_remove = [char for char in rare_chars.index if char not in protected_chars]


translation_table = str.maketrans("", "", "".join(chars_to_remove))
df["text"] = df["text"].str.translate(translation_table)

df["text"] = df["text"].str.lower()

df["text"] = (
    df["text"]
    .str.replace(r"[ \t]+", " ", regex=True)
    .str.replace(r"(?m)^ *$", "", regex=True)
    .str.replace(r"\n{3,}", "\n\n", regex=True)
    .str.strip()
)

# Randomly select 90% of the articles for training
train_df = df.sample(frac=0.9, random_state=42)

# Use the remaining 20% for testing
test_df = df.drop(train_df.index)

# Combine articles into separate corpora
train_text = "\n\n".join(train_df["text"])
test_text = "\n\n".join(test_df["text"])

# Save training and test data
Path("data/sw_train.txt").write_text(train_text, encoding="utf-8")
Path("data/sw_val.txt").write_text(test_text, encoding="utf-8")
