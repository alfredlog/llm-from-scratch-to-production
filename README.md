# LLM from Scratch to Production

[![CI](https://github.com/alfredlog/llm-from-scratch-to-production/actions/workflows/ci.yml/badge.svg)](https://github.com/alfredlog/llm-from-scratch-to-production/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-orange)
![License](https://img.shields.io/badge/license-MIT-green)

Building a language model **from scratch in PyTorch** — from a simple bigram model to a full GPT-style transformer — for the **four national languages of the Democratic Republic of the Congo**: **Kiswahili, Lingala, Kikongo and Tshiluba**.

The second part of the project adapts open-source LLMs to real business use cases (Congolese and German companies) with **LoRA fine-tuning, RAG and production deployment**, and compares them against the model built from scratch.

## Why this project?

- **Understand LLMs from the inside.** Every component (tokenizer, attention, transformer blocks, training loop) is implemented by hand before using any high-level library.
- **Low-resource languages.** Lingala, Kikongo and Tshiluba are spoken by tens of millions of people but have very little digital text and almost no language technology. This project explores how far a small model can go with limited data, and whether closely related Bantu languages help each other (cross-lingual transfer).
- **From research to production.** The project ends with a deployed, tested and benchmarked model — not just a notebook.

## Roadmap

### Part A — Foundations (built from scratch)

| Step | Topic | Status |
|------|-------|--------|
| A0 | Professional repo setup: `uv`, `ruff`, `pytest`, pre-commit, GitHub Actions CI | ✅ |
| A1 | Character-level bigram model, negative log-likelihood loss | 🚧 |
| A2 | Gradient descent and a neural bigram model | ⏳ |
| A3 | Embeddings and a multilayer perceptron (MLP) | ⏳ |
| A4 | Self-attention | ⏳ |
| A5 | Mini-GPT: a complete decoder-only transformer, trained on all four languages | ⏳ |
| A6 | Multilingual BPE tokenizer | ⏳ |

### Part B — Adapting LLMs for business use

| Step | Topic | Status |
|------|-------|--------|
| B1 | Loading and inspecting an open-source LLM (Hugging Face) | ⏳ |
| B2 | LoRA fine-tuning on a business domain (Congolese languages and/or German) | ⏳ |
| B3 | Evaluation (FLORES-200 for the Congolese languages), results stored in PostgreSQL | ⏳ |
| B4 | Benchmark: model from scratch vs. LoRA vs. RAG (quality, cost, latency, size) | ⏳ |
| B5 | Serving with FastAPI, quantization, Docker and continuous deployment | ⏳ |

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
| [Wikipedia (wikimedia/wikipedia)](https://huggingface.co/datasets/wikimedia/wikipedia) | Kiswahili, Lingala, Kikongo | CC BY-SA 4.0 | A1– |
| [FLORES-200](https://huggingface.co/datasets/facebook/flores) | All four languages | CC BY-SA 4.0 | B3 (evaluation) |

Datasets are downloaded by scripts in `scripts/` and are never committed to the repository.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

## Author

**Alfred Mushagalusa Munganga** — Computer Science student at TU Darmstadt
[GitHub](https://github.com/alfredlog) · [LinkedIn](https://www.linkedin.com/in/alfred119)
