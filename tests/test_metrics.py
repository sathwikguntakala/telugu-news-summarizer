import pytest

from telsum.metrics import lead_sentences, numbers, paired_ci, rouge_l, rouge_n, score_one, words


def test_words_keep_vowel_signs():
    assert words("విజయవాడలో, భారీ వర్షాలు!") == ["విజయవాడలో", "భారీ", "వర్షాలు"]


def test_rouge_on_telugu():
    ref = "విజయవాడలో భారీ వర్షాలు కురిశాయి"
    assert rouge_n(ref, ref, 1) == rouge_n(ref, ref, 2) == rouge_l(ref, ref) == 1.0
    assert rouge_n("విజయవాడలో భారీ ఎండలు ఉన్నాయి", ref, 1) == pytest.approx(0.5)
    assert rouge_l("వర్షాలు విజయవాడలో భారీ", ref) == pytest.approx(2 * 2 / 7)
    assert rouge_n("", ref, 1) == 0.0


def test_rouge_l_matches_rouge_score_on_english():
    rs = pytest.importorskip("rouge_score.rouge_scorer")
    a, b = "the cat sat on the red mat today", "a cat was on the mat"
    assert rouge_l(a, b) == pytest.approx(rs.RougeScorer(["rougeL"]).score(b, a)["rougeL"].fmeasure)


def test_invented_numbers():
    article = "ధర ₹1,700 నుంచి 2.5 శాతం పెరిగింది"
    assert numbers("౧౭౦౦") == {"1700"}
    assert score_one("ధర 1700", "ధర", article)["invented_number"] == 0
    assert score_one("ధర 1800", "ధర", article)["invented_number"] == 100


def test_paired_ci():
    old = [{"k": float(i)} for i in range(50)]
    new = [{"k": i + 2.0} for i in range(50)]
    assert paired_ci(new, old, "k") == {"gain": 2.0, "low": 2.0, "high": 2.0}


def test_lead_sentence():
    assert lead_sentences("మొదటి వాక్యం. రెండో వాక్యం.") == "మొదటి వాక్యం."


def test_readme_table_is_filled_from_metrics():
    from telsum.evaluate import compare
    from telsum.readme import END, START, results_block, update

    rows = [{"id": "1", "text": "ఒకటి రెండు మూడు.", "summary": "ఒకటి రెండు"}] * 3
    m = {"base_model": "x/y", **compare(rows, {"base model": ["నాలుగు"] * 3, "fine-tuned": ["ఒకటి రెండు"] * 3})}
    out = update(f"top\n{START}\nold\n{END}\nend", results_block(m))
    assert "old" not in out and "| fine-tuned | 100.0 | 100.0 |" in out and out.endswith("end")
