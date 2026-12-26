"""Before/after comparison on the held-out test set.

    python -m telsum.evaluate --config configs/sarvam-1.json --limit 300

Scores three systems on the same articles: the article's first sentence, the
base model, and the fine-tuned model. Writes results/metrics.json and
results/samples.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import encode_prompt, read_jsonl, write_jsonl
from .metrics import lead_sentences, paired_ci, score_one, summarise
from .model import generate, load_for_inference, load_tokenizer

KEYS = ("chrf", "rouge1", "rouge2", "rougeL")


def compare(rows: list[dict], outputs: dict[str, list[str]]) -> dict:
    scores = {name: [score_one(p, r["summary"], r["text"]) for p, r in zip(preds, rows, strict=True)]
              for name, preds in outputs.items()}
    gains = {f"fine-tuned vs {o}": {k: paired_ci(scores["fine-tuned"], scores[o], k) for k in KEYS}
             for o in outputs if o != "fine-tuned" and "fine-tuned" in outputs}
    return {"examples": len(rows), "scores": {k: summarise(v) for k, v in scores.items()}, "gains_95ci": gains}


def write_samples(rows: list[dict], outputs: dict[str, list[str]], path: Path, n: int = 10) -> None:
    """First n test articles, not hand-picked ones."""
    lines = ["# Sample outputs", "", f"The first {n} test articles, in order. Nothing is hand-picked.", ""]
    for i, r in enumerate(rows[:n]):
        lines += [f"## Article {r['id']}", "", f"**Reference:** {r['summary']}", ""]
        for name, preds in outputs.items():
            lines += [f"**{name}:** {preds[i] or '(empty)'}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/sarvam-1.json")
    p.add_argument("--adapter", default=None, help="default: runs/<config name>/adapter")
    p.add_argument("--data", default="data/test.jsonl")
    p.add_argument("--limit", type=int, default=None, help="use only the first N test articles")
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    adapter = a.adapter or f"runs/{Path(a.config).stem}/adapter"
    rows = read_jsonl(a.data)[: a.limit]
    tok = load_tokenizer(cfg["base_model"])
    prompts = [encode_prompt(tok, r["text"], cfg["max_prompt"]) for r in rows]

    outputs = {"first sentence": [lead_sentences(r["text"]) for r in rows]}
    for name, ad in (("base model", None), ("fine-tuned", adapter)):
        print(name)
        model = load_for_inference(cfg["base_model"], ad, cfg["four_bit"])
        outputs[name] = generate(model, tok, prompts, cfg["max_summary"], a.batch_size)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res = Path("results")
    res.mkdir(exist_ok=True)
    report = {"base_model": cfg["base_model"], **compare(rows, outputs)}
    (res / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_jsonl([{"id": r["id"], **{k: v[i] for k, v in outputs.items()}} for i, r in enumerate(rows)],
                res / "predictions.jsonl")
    write_samples(rows, outputs, res / "samples.md")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
