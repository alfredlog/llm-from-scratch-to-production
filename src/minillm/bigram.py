import torch


class BigramModel:
    def __init__(self, vocab_size: int):
        """A statistical bigram language model with Laplace smoothing.

        The model estimates the probability of the next token
        based solely on the current token.
        """
        if vocab_size <= 0:
            raise ValueError("Vocabulary size must be greater than zero.")
        self.vocab_size = vocab_size

        # Rows represent current tokens, columns represent next tokens.
        self.counts = torch.zeros(vocab_size, vocab_size, dtype=torch.int64)

        # Store the conditional probability of each token transition.
        self.probs = torch.zeros(vocab_size, vocab_size)

        # Track whether the model has been successfully fitted.
        self.is_fitted = False

    def _validate_ids(self, ids: torch.Tensor) -> None:
        """Validate the dimensions, data type, and range of token IDs."""

        # Reject floating-point, complex, and boolean tensors.
        if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
            raise TypeError("The tensor 'ids' must contain only integer values.")

        # Ensure that every token ID belongs to the vocabulary.
        if not ((ids >= 0).all().item() and (ids < self.vocab_size).all().item()):
            raise ValueError(f"Token IDs must be in the range [0, {self.vocab_size - 1}].")

        if ids.dim() == 0:
            raise ValueError("The tensor 'ids' must have at least one dimension.")

    def _get_pairs(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract consecutive token pairs along the last dimension."""

        # Use int64 to ensure safe arithmetic and tensor indexing.
        ids = ids.long()

        # Extract pairs before flattening to avoid artificial
        # transitions between independent sequences.
        x = ids[..., :-1].flatten()
        y = ids[..., 1:].flatten()

        # At least one consecutive token pair is required.
        if len(x) == 0 or len(y) == 0:
            raise ValueError("No consecutive tokens found")
        return x, y

    def fit(self, ids: torch.Tensor) -> None:
        """Estimate conditional token probabilities from the corpus."""

        self._validate_ids(ids)
        x, y = self._get_pairs(ids)

        n = self.vocab_size

        # Map each token pair (x, y) to a unique linear index.
        p_1d = x.long() * n + y.long()

        # Count all token transitions using vectorized operations.
        # Ensure that unobserved transitions are also represented.
        self.counts = torch.bincount(p_1d, minlength=n * n).view(n, n)

        # Apply Laplace smoothing to avoid zero-probability transitions.
        self.counts += 1

        # Normalize each row to obtain a conditional probability
        # distribution over all possible next tokens.
        self.probs = self.counts / self.counts.sum(dim=1, keepdim=True)

        self.is_fitted = True

    def nll(self, ids: torch.Tensor) -> float:
        """Compute the mean negative log-likelihood of token transitions."""
        if not self.is_fitted:
            raise RuntimeError("You have to do fit first")

        self._validate_ids(ids)

        x, y = self._get_pairs(ids)

        # Retrieve the learned probabilities of observed transitions.
        prob_p = self.probs[x, y]

        # Convert probabilities into log-probabilities.
        log_prob = torch.log(prob_p)

        # Average over all transitions and return a Python float.
        return -log_prob.mean().item()

    def sample(self, start_id: int, length: int, generator: torch.Generator) -> list[int]:
        """Generate new tokens using autoregressive sampling.

        Returns the full sequence, including the initial token.
        The output therefore contains length + 1 tokens.
        """

        if not self.is_fitted:
            raise RuntimeError("You have to do fit first")
        if length <= 0:
            raise ValueError("the length must be bigger than 0")
        if start_id >= self.vocab_size or start_id < 0:
            raise ValueError(
                f"the start_id must be in the interval between 0 and vocab_size: {self.vocab_size}"
            )

        # Initialize the sequence with the starting token.
        sample_word = [start_id]

        # Generate each token conditionally on the previous token.
        for i in range(length):
            # Sample from the learned conditional distribution
            # instead of always selecting the most likely token.
            next_token = torch.multinomial(
                self.probs[sample_word[i]], num_samples=1, generator=generator
            )

            sample_word.append(next_token.item())

        return sample_word
