import torch


def test_torch_available():
    x = torch.tensor([1, 2, 3])
    assert x.sum().item() == 6
