# RAG question-answering bot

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

