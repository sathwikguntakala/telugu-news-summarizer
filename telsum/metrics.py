"""Summary metrics that work for Telugu.

The popular `rouge_score` package keeps only a-z and 0-9 by default, so every
Telugu summary scores 0. ROUGE is implemented here on Unicode words instead.
chrF works on characters, which suits Telugu better: long inflected words can
differ by one suffix and still mean nearly the same thing.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np

from .data import normalise, telugu_share

DIGITS = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")


def words(s: str) -> list[str]:
    """Split on spaces and punctuation, keeping vowel signs attached to letters."""
    s = normalise(s).lower().translate(DIGITS)
    return "".join(c if unicodedata.category(c)[0] in "LMN" or c in "\u200c\u200d" else " " for c in s).split()


def _f1(hit: int, n_pred: int, n_ref: int) -> float:
    return 2 * hit / (n_pred + n_ref) if n_pred + n_ref else 0.0


def rouge_n(pred: str, ref: str, n: int) -> float:
    a, b = (Counter(zip(*(words(s)[i:] for i in range(n)))) for s in (pred, ref))
    return _f1(sum((a & b).values()), sum(a.values()), sum(b.values()))


def rouge_l(pred: str, ref: str) -> float:
    a, b = words(pred), words(ref)
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return _f1(row[-1], len(a), len(b))


def numbers(s: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", s.translate(DIGITS).replace(",", "")))


def score_one(pred: str, ref: str, article: str) -> dict[str, float]:
    from sacrebleu.metrics import CHRF

    nums = numbers(pred)
    return {
        "chrf": CHRF().sentence_score(normalise(pred), [normalise(ref)]).score,
        "rouge1": 100 * rouge_n(pred, ref, 1),
        "rouge2": 100 * rouge_n(pred, ref, 2),
        "rougeL": 100 * rouge_l(pred, ref),
        "telugu_share": 100 * telugu_share(pred),
        # Simple fact check: does it state a number the article never mentions?
        "invented_number": 100.0 * bool(nums - numbers(article)),
        "words": float(len(words(pred))),
    }


def summarise(scores: list[dict]) -> dict[str, float]:
    return {k: round(float(np.mean([s[k] for s in scores])), 2) for k in scores[0]}


def paired_ci(new: list[dict], old: list[dict], key: str, n: int = 5000, seed: int = 0) -> dict[str, float]:
    """Mean gain of `new` over `old` on the same articles, with a 95% bootstrap interval."""
    d = np.array([a[key] - b[key] for a, b in zip(new, old, strict=True)])
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"gain": round(float(d.mean()), 2), "low": round(float(lo), 2), "high": round(float(hi), 2)}


def lead_sentences(text: str, n: int = 1) -> str:
    """Baseline: the article's opening sentence(s). Strong for news."""
    return " ".join(re.split(r"(?<=[.!?।])\s+", normalise(text))[:n])
