# RAG course-notes bot and release pipeline

Answers questions from the text files in `docs/` using retrieval-augmented generation.
No RAG framework, paid service or API key is used.

## Setup (Linux, macOS or WSL)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-dev.txt
    pip install -e .

## Run

    python -m rag.app "What is a smoke test?"

The default `extractive` model is offline and returns the best chunk. For a real language model,
install Ollama, run `ollama pull llama3.2:1b`, then add `--llm ollama`.

## Test and evaluate

    pytest --cov=src
    python eval/evaluate.py
    mutmut run
    mutmut results


![ci](https://github.com/rao636627-pixel/rag-release-pipeline/actions/workflows/ci.yml/badge.svg)

## Release

1. Merge a pull request into `main`.
2. `cd` tests, builds and pushes `ghcr.io/rao636627-pixel/rag-release-pipeline:<commit SHA>`.
3. The staging job runs the smoke test.
4. Open the run, choose **Review deployments** and approve `production`.

## Rollback

Actions → rollback → Run workflow → enter the full SHA of an earlier release → approve.

## Example

    python -m rag.app "What is Docker?"
