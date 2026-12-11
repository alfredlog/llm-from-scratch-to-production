import math
from pathlib import Path

import torch

from minillm.bigram import BigramModel
from minillm.tokenizer import CharTokenizer


def read_txt(root: Path | str) -> str:
    with open(root, "r", encoding="utf-8") as f:
        return f.read()


# Load the training and validation corpora.
sw_train = read_txt("data/sw_train.txt")
sw_val = read_txt("data/sw_val.txt")

# Build the vocabulary exclusively from the training corpus
# to prevent data leakage.
tokenizer = CharTokenizer(sw_train)

# Encode both corpora using the same vocabulary.
encoded_train = tokenizer.encode(sw_train)
encoded_val = tokenizer.encode(sw_val)

# Convert token IDs into PyTorch tensors.
train_data = torch.tensor(encoded_train)
val_data = torch.tensor(encoded_val)

# Initialize and fit the statistical bigram language model.
model = BigramModel(tokenizer.vocab_size)
model.fit(train_data)

# Evaluate the average negative log-likelihood on both datasets.
train_log = model.nll(train_data)
val_log = model.nll(val_data)

# Generate 300 new tokens using a fixed seed for reproducibility.
generate = model.sample(4, 300, torch.Generator().manual_seed(42))

# Decode the generated token sequence back into readable text.
generate_decoded = tokenizer.decode(generate)

# Report model performance and the uniform probability baseline.
print(f"log for train data {train_log}")
print(f"log for validation data {val_log}")
print(f"log(V) {math.log(tokenizer.vocab_size)}")

# Inspect the vocabulary size and its character composition.
print(tokenizer.vocab_size)
print(tokenizer.chars)

# Display the generated text for qualitative evaluation.
print(f"{generate_decoded}")
