class CharTokenizer:
    def __init__(self, text: str):

        self.chars = ["<UNK>"] + sorted(set(text))
        self.itos = dict(enumerate(self.chars))
        self.stoi = {letter: number for number, letter in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(char, 0) for char in text]

    def decode(self, ids: list[int]) -> str:
        chars = [self.itos[i] for i in ids]
        return "".join(chars)
