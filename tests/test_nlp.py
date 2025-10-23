from src.nlp import NLPEngine


def test_summarize_chunks_basic():
    eng = NLPEngine("tfidf")
    out = eng.summarize_chunks("A. ب. C!", max_lines=3)
    lines = [line for line in out.splitlines() if line.strip()]
    assert 1 <= len(lines) <= 3
    assert all(line.startswith("- ") for line in lines)


def test_summarize_alias():
    eng = NLPEngine()
    out = eng.summarize(["سطر أول", "سطر ثاني", "سطر ثاني"], max_lines=2)
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 2
