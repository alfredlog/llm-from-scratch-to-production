# LLM from Scratch to Production

[![CI](https://github.com/alfredlog/llm-from-scratch-to-production/actions/workflows/ci.yml/badge.svg)](https://github.com/alfredlog/llm-from-scratch-to-production/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-orange)
![License](https://img.shields.io/badge/license-MIT-green)

Building a language model **from scratch in PyTorch** — from a simple bigram model to a full GPT-style transformer — for the **four national languages of the Democratic Republic of the Congo**: **Kiswahili, Lingala, Kikongo and Tshiluba**.

The second part applies the same techniques to a concrete use case: an **offline medical assistant for healthcare workers in the DR Congo** (starting with Bukavu), built by adapting open-source LLMs with **RAG, LoRA fine-tuning, careful evaluation and production deployment**.

## Why this project?

- **Understand LLMs from the inside.** Every component (tokenizer, attention, transformer blocks, training loop) is implemented by hand before using any high-level library.
- **Low-resource languages.** Lingala, Kikongo and Tshiluba are spoken by tens of millions of people but have very little digital text and almost no language technology. This project explores how far a small model can go with limited data, and whether closely related Bantu languages help each other (cross-lingual transfer).
- **Healthcare where connectivity is limited.** Clinicians in the DR Congo mostly work in French while many patients speak Kiswahili or Lingala, and internet access is not always reliable. A small, offline-capable assistant grounded in national and WHO guidelines could help — if it is evaluated carefully and used under clinical supervision.
- **From research to production.** The project ends with a deployed, tested and benchmarked model — not just a notebook.

## Roadmap

### Part A — Foundations (built from scratch)

| Step | Topic | Status |
|------|-------|--------|
| A0 | Professional repo setup: `uv`, `ruff`, `pytest`, pre-commit, GitHub Actions CI | ✅ |
| A1 | Character-level bigram model, negative log-likelihood loss and perplexity | ✅ |
| A2 | Gradient descent and a neural bigram model | 🚧 |
| A3 | Embeddings and a multilayer perceptron (MLP) | ⏳ |
| A4 | Self-attention | ⏳ |
| A5 | Mini-GPT: a complete decoder-only transformer, trained on all four languages | ⏳ |
| A6 | Multilingual BPE tokenizer | ⏳ |

### Part B — Offline medical assistant for the DR Congo

| Step | Topic | Status |
|------|-------|--------|
| B1 | Running and inspecting an open-source LLM locally, and mapping its architecture to Part A | ⏳ |
| B2 | Building a dataset from Congolese and WHO clinical guidelines (malaria, cholera, malnutrition, mpox…) in French and Kiswahili | ⏳ |
| B3 | Evaluation with a clinician-validated test set and safety checks (knowing when to say "I don't know" and refer), results stored in PostgreSQL | ⏳ |
| B4 | Benchmark: RAG vs. LoRA fine-tuning vs. both (quality, latency, memory) | ⏳ |
| B5 | Offline serving with FastAPI, quantization, Docker and continuous deployment | ⏳ |

> **Disclaimer:** this is a learning and research project. It is not a medical device and must not be used for diagnosis or treatment without clinical validation, supervision and the required regulatory approval.

## Results

### A1 — Character-level bigram model (Kiswahili Wikipedia)

| Metric | Value |
|--------|-------|
| Vocabulary size (V) | 50 |
| Uniform baseline loss, log(V) | 3.91 |
| Train loss (NLL) | 2.398 |
| Validation loss (NLL) | 2.400 |
| Validation perplexity | 11.0 (vs. 50 for random guessing) |

Train and validation losses are almost identical: with only V² parameters, a bigram model cannot overfit millions of characters. Its limit is context — it only sees one previous character, so it produces Kiswahili-looking syllables but no real words. Note: losses are only comparable between models that share the same tokenizer and validation set.

## Project structure

```
llm-from-scratch-to-production/
├── .github/workflows/ci.yml   # CI: lint, format check and tests on every push / PR
├── src/minillm/               # the Python package
├── scripts/                   # data preparation, training and sampling entry points
├── tests/                     # pytest test suite
├── data/                      # datasets (not tracked by git)
├── .pre-commit-config.yaml    # local checks before each commit
└── pyproject.toml             # project metadata, dependencies and tool configuration
```

## Getting started

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Clone the repository
git clone https://github.com/alfredlog/llm-from-scratch-to-production.git
cd llm-from-scratch-to-production

# Install the exact dependency versions from uv.lock (including dev tools)
uv sync

# Enable the pre-commit hooks
uv run pre-commit install

# Run the test suite
uv run pytest
```

## Development workflow

- One branch per step (e.g. `feat/a1-bigram`), merged through a pull request.
- `main` is protected: CI must pass before merging.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `chore:`).
- Tests check invariants (shapes, probabilities, reproducibility, "the loss decreases on a tiny batch"), not model quality. Model quality is measured separately in the evaluation step.

## Data and licenses

| Dataset | Languages | License | Used in |
|---------|-----------|---------|---------|
| [Wikipedia (wikimedia/wikipedia)](https://huggingface.co/datasets/wikimedia/wikipedia), dump `20231101` | Kiswahili (A1–A4), Lingala, Kikongo (A5–) | CC BY-SA 4.0 | A1– |
| [FLORES-200](https://huggingface.co/datasets/facebook/flores) | All four languages | CC BY-SA 4.0 | B3 (evaluation) |

Datasets are downloaded by scripts in `scripts/` and are never committed to the repository.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

## Author

**Alfred Mushagalusa Munganga** — Computer Science student at TU Darmstadt
[GitHub](https://github.com/alfredlog) · [LinkedIn](https://www.linkedin.com/in/alfred119)