import pytest

from rag import app
from rag.core import NO_ANSWER, Chunk, answer, build_prompt, chunk_text, cosine, retrieve
from rag.embedder import TfidfEmbedder, tokenize

INDEX = [Chunk("alpha", "a.txt", [1.0, 0.0]), Chunk("beta", "b.txt", [0.0, 1.0])]


def fake_embed(_text):
    return [1.0, 0.0]


def test_chunk_overlap():
    assert chunk_text("abcdefgh", 4, 2) == ["abcd", "cdef", "efgh"]


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", 2, 2)


def test_cosine_zero_vector():
    assert cosine([0, 0], [1, 1]) == 0.0


def test_retrieve_filters_low_scores():
    assert [h.source for h in retrieve("q", INDEX, fake_embed)] == ["a.txt"]


def test_prompt_has_question_and_source():
    prompt = build_prompt("why?", retrieve("q", INDEX, fake_embed))
    assert "why?" in prompt and "a.txt" in prompt


def test_answer_without_hits_does_not_call_model():
    def llm(_prompt):
        raise AssertionError("model must not be called")

    assert answer("q", [], fake_embed, llm).text == NO_ANSWER


def test_embedder_is_repeatable():
    embed = TfidfEmbedder(["git branch", "docker image"])
    assert embed("git") == embed("git")
    assert tokenize("The images") == ["image"]


def test_cli_answers_from_documents(tmp_path, capsys):
    (tmp_path / "d.txt").write_text("Docker builds images.", encoding="utf-8")
    app.main(["docker images", "--docs", str(tmp_path)])
    assert "d.txt" in capsys.readouterr().out
