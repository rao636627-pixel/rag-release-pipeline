"""Command-line entry point: python -m rag.app "your question"."""
import argparse
import json
import urllib.request
from pathlib import Path

from rag.core import Chunk, answer, chunk_text
from rag.embedder import TfidfEmbedder

SIZE = 200
OVERLAP = 40
# Sparse TF-IDF scores are lower than neural embedding scores (see report).
MIN_SCORE = 0.15
OLLAMA_URL = "http://localhost:11434/api/generate"


def build_index(folder: Path, size: int = SIZE, overlap: int = OVERLAP):
    """Return (index, embed) for every .txt file in the folder."""
    pieces = [
        (path.name, piece)
        for path in sorted(folder.glob("*.txt"))
        for piece in chunk_text(path.read_text(encoding="utf-8"), size, overlap)
    ]
    if not pieces:
        raise ValueError(f"no .txt documents found in {folder}")
    embed = TfidfEmbedder([piece for _, piece in pieces])
    return [Chunk(piece, name, embed(piece)) for name, piece in pieces], embed


def extractive_llm(prompt: str) -> str:
    """Offline stand-in model: return the best-ranked chunk."""
    after_header = prompt.split("[Source: ", 1)[1].split("]\n", 1)[1]
    return after_header.split("\n\n[Source: ")[0].split("\n\nQuestion: ")[0].strip()


def ollama_llm(prompt: str, model: str = "llama3.2:1b") -> str:
    """Ask a local Ollama model. No API key is needed."""
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(
        OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["response"].strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ask the documents a question.")
    parser.add_argument("question")
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--llm", choices=["extractive", "ollama"], default="extractive")
    args = parser.parse_args(argv)
    index, embed = build_index(Path(args.docs))
    llm = ollama_llm if args.llm == "ollama" else extractive_llm
    result = answer(args.question, index, embed, llm, min_score=MIN_SCORE)
    print(result.text)
    if result.sources:
        print("Sources:", ", ".join(result.sources))


if __name__ == "__main__":
    main()
