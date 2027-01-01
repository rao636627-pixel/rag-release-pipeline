"""Tests added to kill mutants that survived the baseline run."""
import io
import json
import math

import pytest

from rag import app
from rag.core import (
    NO_ANSWER,
    Answer,
    Chunk,
    Hit,
    answer,
    build_prompt,
    chunk_text,
    cosine,
    retrieve,
)
from rag.embedder import TfidfEmbedder, tokenize


def unit(_text):
    return [1.0, 0.0]


def chunk(name, x, y=0.0):
    return Chunk(name, name + ".txt", [x, y])


@pytest.mark.parametrize("size,overlap,message", [
    (0, 0, "size must be positive"),
    (-1, 0, "size must be positive"),
    (3, -1, "overlap must not be negative"),
    (3, 3, "overlap must be smaller than size"),
])
def test_chunk_errors(size, overlap, message):
    with pytest.raises(ValueError) as error:
        chunk_text("abc", size, overlap)
    assert str(error.value) == message


@pytest.mark.parametrize("text,size,overlap,expected", [
    ("", 3, 1, []),
    ("a", 1, 0, ["a"]),
    ("ab", 1, 0, ["a", "b"]),
    ("abcde", 2, 0, ["ab", "cd", "e"]),
    ("abcd", 4, 2, ["abcd"]),
    ("abcde", 4, 2, ["abcd", "cde"]),
])
def test_chunk_edges(text, size, overlap, expected):
    assert chunk_text(text, size, overlap) == expected


def test_cosine_values():
    assert cosine([3, 4], [3, 4]) == 1.0
    assert cosine([1, 2], [3, 4]) == pytest.approx(11 / math.sqrt(125))
    assert cosine([1, 0], [0, 0]) == 0.0
    assert cosine([0.5, 0], [0.5, 0]) == 1.0


def test_cosine_rejects_different_lengths():
    with pytest.raises(ValueError):
        cosine([1], [1, 2])


def test_retrieve_ranks_best_first_and_keeps_tie_order():
    index = [chunk("low", 1, 1), chunk("first", 2), chunk("second", 3)]
    hits = retrieve("q", index, unit)
    assert [h.text for h in hits] == ["first", "second", "low"]
    assert hits[0] == Hit("first", "first.txt", 1.0)


def test_retrieve_default_k_and_small_k():
    index = [chunk(n, 1) for n in "abcd"]
    assert len(retrieve("q", index, unit)) == 3
    assert [h.text for h in retrieve("q", index, unit, k=1)] == ["a"]
    assert retrieve("q", index, unit, k=0) == []


def test_retrieve_default_threshold():
    just_above = chunk("above", 0.31, math.sqrt(1 - 0.31**2))
    just_below = chunk("below", 0.29, math.sqrt(1 - 0.29**2))
    assert [h.text for h in retrieve("q", [just_below, just_above], unit)] == ["above"]


def test_retrieve_includes_score_equal_to_threshold():
    assert len(retrieve("q", [chunk("a", 1)], unit, min_score=1.0)) == 1


def test_retrieve_embeds_the_query():
    seen = []

    def embed(text):
        seen.append(text)
        return [1.0, 0.0]

    retrieve("my question", [], embed)
    assert seen == ["my question"]


def test_exact_prompt():
    hits = [Hit("one", "a.txt", 1.0), Hit("two", "b.txt", 0.5)]
    assert build_prompt("Why?", hits) == (
        "Answer in one full sentence using only the chunks below. "
        "If no chunk covers the question, reply \"I don't know\".\n\n"
        "[Source: a.txt]\none\n\n[Source: b.txt]\ntwo\n\nQuestion: Why?\nAnswer:"
    )


def test_answer_passes_prompt_and_deduplicates_sources():
    index = [Chunk("x", "a.txt", [1, 0]), Chunk("y", "a.txt", [1, 0])]
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return "reply"

    assert answer("Why?", index, unit, llm) == Answer("reply", ["a.txt"])
    assert prompts == [build_prompt("Why?", retrieve("Why?", index, unit))]


def test_answer_refusal_is_exact():
    assert answer("q", [], unit, str) == Answer("I don't know", [])
    assert NO_ANSWER == "I don't know"


def test_answer_respects_defaults_k_and_min_score():
    index = [chunk(n, 1) for n in "abcd"]
    assert len(answer("q", index, unit, str).sources) == 3
    assert answer("q", index, unit, str, k=1).sources == ["a.txt"]
    assert answer("q", index, unit, str, min_score=1.1).sources == []
    weak = [chunk("w", 0.31, math.sqrt(1 - 0.31**2))]
    assert answer("q", weak, unit, str).sources == ["w.txt"]
    weaker = [chunk("v", 0.29, math.sqrt(1 - 0.29**2))]
    assert answer("q", weaker, unit, str).sources == []


def test_tokenize_rules():
    assert tokenize("The GAS tests, a bus and dogs!") == ["gas", "test", "bus", "dog"]


def test_embedder_weights_are_tfidf():
    embed = TfidfEmbedder(["git branch", "git image"])
    assert len(embed("")) == 4096
    assert sum(embed("git")) == pytest.approx(1.0)
    rare = math.log(3 / 2) + 1
    assert sum(embed("branch")) == pytest.approx(rare)
    assert sum(embed("branch branch")) == pytest.approx((1 + math.log(2)) * rare)
    assert sum(embed("unseen")) == pytest.approx(math.log(3) + 1)


def test_embedder_adds_colliding_tokens():
    embed = TfidfEmbedder(["git image"], dims=1)
    assert embed("git image") == [pytest.approx(2.0)]


def test_build_index(tmp_path):
    (tmp_path / "b.txt").write_text("b" * 250, encoding="utf-8")
    (tmp_path / "a.txt").write_text("café", encoding="utf-8")
    (tmp_path / "skip.md").write_text("no", encoding="utf-8")
    index, embed = app.build_index(tmp_path)
    assert [(c.source, len(c.text)) for c in index] == [
        ("a.txt", 4), ("b.txt", 200), ("b.txt", 90)]
    assert index[0].text == "café"
    assert index[0].vector == embed("café")
    assert embed.total == 3


def test_build_index_without_documents(tmp_path):
    with pytest.raises(ValueError) as error:
        app.build_index(tmp_path)
    assert str(error.value) == f"no .txt documents found in {tmp_path}"


def test_extractive_llm_returns_only_first_chunk():
    hits = [Hit("first ]\n chunk", "a.txt", 1.0), Hit("second", "b.txt", 0.5)]
    assert app.extractive_llm(build_prompt("q", hits)) == "first ]\n chunk"
    assert app.extractive_llm(build_prompt("q", hits[1:])) == "second"


def test_extractive_llm_keeps_marker_text_inside_chunk():
    text = "x [Source: y]\nz"
    assert app.extractive_llm(build_prompt("q", [Hit(text, "a.txt", 1.0)])) == text


def test_ollama_request(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(json.dumps({"response": " hi \n"}).encode())

    monkeypatch.setattr(app.urllib.request, "urlopen", fake_urlopen)
    assert app.ollama_llm("p") == "hi"
    request, timeout = calls[0]
    assert request.full_url == "http://localhost:11434/api/generate"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == {"model": "llama3.2:1b", "prompt": "p", "stream": False}
    assert timeout == 120


def test_main_prints_answer_and_sources(tmp_path, monkeypatch, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("docker image", encoding="utf-8")
    (tmp_path / "docs" / "b.txt").write_text("docker image", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    app.main(["docker image"])
    assert capsys.readouterr().out == "docker image\nSources: a.txt, b.txt\n"


def test_main_refuses_without_sources(tmp_path, capsys):
    (tmp_path / "a.txt").write_text("docker image", encoding="utf-8")
    app.main(["nitrogen", "--docs", str(tmp_path)])
    assert capsys.readouterr().out == "I don't know\n"


def test_main_uses_ollama_and_min_score(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.txt").write_text("docker image", encoding="utf-8")
    monkeypatch.setattr(app, "ollama_llm", lambda prompt: "from ollama")
    app.main(["docker", "--llm", "ollama", "--docs", str(tmp_path)])
    assert capsys.readouterr().out.startswith("from ollama\n")
    seen = {}

    def fake_answer(*args, **kwargs):
        seen.update(kwargs)
        return Answer("ok", [])

    monkeypatch.setattr(app, "answer", fake_answer)
    app.main(["docker", "--docs", str(tmp_path)])
    assert seen == {"min_score": 0.15}


def test_main_help(capsys):
    with pytest.raises(SystemExit):
        app.main(["--help"])
    out = capsys.readouterr().out
    assert "Ask the documents a question." in out
    assert "--llm {extractive,ollama}" in out


def test_main_rejects_unknown_model():
    with pytest.raises(SystemExit):
        app.main(["q", "--llm", "other"])
