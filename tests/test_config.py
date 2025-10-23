from src.nlp import NLPEngine


def test_nlp_fallback():
    nlp = NLPEngine("tfidf")  # نجبره على السقوط
    out = nlp.naive_summarize(
        "هذا نص تجريبي. يحتوي على بعض الجمل الطويلة قليلاً لقياس التلخيص.", max_lines=2
    )
    assert isinstance(out, str) and len(out) > 0
