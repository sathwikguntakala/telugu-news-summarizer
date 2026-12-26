import pytest

from telsum.data import PROMPT, clean_splits, encode_example, encode_prompt, normalise, telugu_share
from telsum.model import load_tokenizer


def test_normalise_keeps_joiners_and_drops_zero_width_space():
    assert normalise(" క్\u200cష \u200b  అ\n") == "క్\u200cష అ"


def test_telugu_share():
    assert telugu_share("తెలుగు") == 1.0
    assert telugu_share("hello") == 0.0
    assert telugu_share("123 !") == 0.0


def test_training_never_contains_test_articles(rows):
    raw = {"train": rows, "validation": rows[4:8], "test": rows[:4]}
    out, stats = clean_splits(raw)
    ids = {k: {r["id"] for r in v} for k, v in out.items()}
    assert len(ids["test"]) == 4
    assert not ids["train"] & (ids["test"] | ids["validation"])
    assert stats["train"]["duplicates"] == 8


def test_english_rows_are_filtered(rows):
    bad = {"id": "x", "text": "word " * 60, "summary": "a short english summary here"}
    out, stats = clean_splits({"train": rows + [bad], "validation": [], "test": []})
    assert stats["train"]["filtered"] == 1


def test_truncation_keeps_the_summary_cue(tiny_model, rows):
    tok = load_tokenizer(tiny_model)
    ids = encode_prompt(tok, rows[0]["text"] * 10, 80)
    assert len(ids) == 80
    assert tok.decode(ids).endswith(PROMPT.split("{text}")[1])
    with pytest.raises(ValueError):
        encode_prompt(tok, "అ", 5)


def test_only_the_summary_is_learned(tiny_model, rows):
    tok = load_tokenizer(tiny_model)
    ex = encode_example(tok, rows[0], 200, 100)
    learned = [t for t in ex["labels"] if t != -100]
    assert learned[-1] == tok.eos_token_id
    assert tok.decode(learned[:-1]) == rows[0]["summary"]
    assert len(ex["labels"]) == len(ex["input_ids"])
