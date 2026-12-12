import math

import pytest
import torch

from minillm.bigram import BigramModel
from minillm.tokenizer import CharTokenizer


@pytest.fixture
def fitted_model():
    text = "habari yako"
    tokenizer = CharTokenizer(text)
    ids = torch.tensor(tokenizer.encode(text))

    model = BigramModel(tokenizer.vocab_size)
    model.fit(ids)

    return tokenizer, ids, model


def test_tokenizer_round_trip():
    text = "habari yako"
    tokenizer = CharTokenizer(text)

    # Verify that encoding and decoding preserve the original text.
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_probability_normalization(fitted_model):
    tokenizer, ids, model = fitted_model

    model.fit(ids)

    # Each row must represent a valid probability distribution.
    assert torch.allclose(
        model.probs.sum(dim=1),
        torch.ones(tokenizer.vocab_size),
    )


def test_uniform_nll():
    vocab_size = 3

    # Each possible token pair occurs exactly once,
    # resulting in a uniform probability distribution.
    ids = torch.tensor([0, 0, 1, 0, 2, 1, 1, 2, 2, 0])

    model = BigramModel(vocab_size)
    model.fit(ids)

    # A uniform model assigns probability 1/V to every transition.
    assert model.nll(ids) == pytest.approx(math.log(vocab_size))


def test_sample_valid_ids(fitted_model):
    tokenizer, ids, model = fitted_model

    model.fit(ids)

    generated_ids = model.sample(ids[0].item(), 100, torch.Generator().manual_seed(42))

    # The returned sequence includes the initial token.
    assert len(generated_ids) == 101
    assert generated_ids[0] == ids[0].item()

    # Every generated token must belong to the vocabulary.
    assert all(0 <= i < tokenizer.vocab_size for i in generated_ids)


def test_sample_reproducibility(fitted_model):
    tokenizer, ids, model = fitted_model

    model.fit(ids)

    # Use independent generators with the same seed
    # to verify reproducible sampling.
    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    sample_1 = model.sample(ids[0].item(), 100, generator_1)
    sample_2 = model.sample(ids[0].item(), 100, generator_2)

    assert sample_1 == sample_2
    assert tokenizer.decode(sample_1) == tokenizer.decode(sample_2)


def test_nll_before_fit():
    model = BigramModel(vocab_size=3)
    ids = torch.tensor([0, 1, 2])

    with pytest.raises(RuntimeError):
        model.nll(ids)


def test_sample_before_fit():
    model = BigramModel(vocab_size=3)
    generator = torch.Generator().manual_seed(42)

    with pytest.raises(RuntimeError):
        model.sample(0, 10, generator)
