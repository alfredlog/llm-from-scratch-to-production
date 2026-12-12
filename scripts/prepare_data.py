import re
import string
import unicodedata
from pathlib import Path

import pandas as pd


def remove_accents(text: str) -> str:
    normalized_text = unicodedata.normalize("NFKD", text)

    return "".join(char for char in normalized_text if not unicodedata.combining(char))


TRANSLATION_TABLE = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "–": "-",
        "—": "-",
        "‐": "-",
        "‑": "-",
        "−": "-",
        "…": "...",
        "\xa0": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u3000": " ",
        "\u200b": None,
        "\u200e": None,
        "\u200f": None,
        "\u00ad": None,
    }
)


def normalize_characters(text: str) -> str:
    return text.translate(TRANSLATION_TABLE)


def normalize_whitespace(text: str) -> str:
    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse consecutive spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces surrounding line breaks.
    text = re.sub(r" *\n *", "\n", text)

    # Preserve paragraph boundaries while removing excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_text(text: str) -> str:
    text = text.lower()
    text = remove_accents(text)
    text = normalize_characters(text)
    text = normalize_whitespace(text)

    return text


def main() -> None:
    df = pd.read_parquet(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.sw/train-00000-of-00001.parquet"
    )

    # Drop rows with missing text.
    df = df.dropna(subset=["text"])

    df["text"] = df["text"].apply(clean_text)

    # Define the allowed character set for the Swahili corpus.
    allowed_chars = set(string.ascii_lowercase + string.digits + ".,!?;:'\"()-" + " \n")

    # Remove characters that do not belong to the whitelist.
    df["text"] = df["text"].apply(
        lambda text: "".join(char for char in text if char in allowed_chars)
    )

    # Normalize whitespace introduced by character removal.
    df["text"] = df["text"].apply(normalize_whitespace)

    # Delete short texts.
    df = df[df["text"].str.len() >= 80]

    # Delete duplicates.
    df = df.drop_duplicates(subset=["text"])

    # Reset the index.
    df = df.reset_index(drop=True)

    # Randomly select 90% of the articles for training.
    train_df = df.sample(frac=0.9, random_state=42)

    # Use the remaining 10% for validation.
    val_df = df.drop(train_df.index)

    # Combine articles into separate corpora.
    train_text = "\n\n".join(train_df["text"])
    val_text = "\n\n".join(val_df["text"])

    # Save training and validation data.
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("data/sw_train.txt").write_text(train_text, encoding="utf-8")
    Path("data/sw_val.txt").write_text(val_text, encoding="utf-8")


if __name__ == "__main__":
    main()
