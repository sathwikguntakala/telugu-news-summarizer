"""Publish the LoRA adapter to Hugging Face with a model card built from real results.

    hf auth login
    python -m telsum.publish --repo <username>/telugu-news-summarizer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def model_card(metrics: dict, repo: str) -> str:
    s = metrics["scores"]
    table = "\n".join(f"| {n} | {v['chrf']} | {v['rouge1']} | {v['rouge2']} | {v['rougeL']} | {v['invented_number']}% |"
                      for n, v in s.items())
    return f"""---
language: te
license: cc-by-nc-sa-4.0
base_model: {metrics['base_model']}
library_name: peft
pipeline_tag: summarization
datasets: [csebuetnlp/xlsum]
tags: [telugu, summarization, lora, qlora]
---

# {repo.split('/')[-1]}

LoRA adapter for `{metrics['base_model']}` that writes one-paragraph summaries of Telugu news articles.
Made by Sathwik Guntakala.

## Results

{metrics['examples']} held-out XL-Sum Telugu test articles, greedy decoding.

| System | chrF | ROUGE-1 | ROUGE-2 | ROUGE-L | States a number not in the article |
|---|---|---|---|---|---|
{table}

ROUGE is computed on Unicode words. Scores from the default `rouge_score` package are not comparable.

## Limits

- Trained on BBC news style; other kinds of text may work poorly.
- It can state things the article does not say. Check a summary before relying on it.
- Long articles are cut, so facts near the end can be missed.

## License

Non-commercial use only. XL-Sum is CC BY-NC-SA 4.0 and its articles belong to the BBC. The base model has its own license, which also applies.
"""


def main() -> None:
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--adapter", default="runs/sarvam-1/adapter")
    p.add_argument("--public", action="store_true", help="default is a private repository")
    a = p.parse_args()
    metrics = Path("results/metrics.json")
    if not metrics.exists():
        p.error("run telsum.evaluate first, so the model card has real numbers")
    card = model_card(json.loads(metrics.read_text(encoding="utf-8")), a.repo)
    (Path(a.adapter) / "README.md").write_text(card, encoding="utf-8")
    api = HfApi()
    api.create_repo(a.repo, private=not a.public, exist_ok=True)
    print(api.upload_folder(repo_id=a.repo, folder_path=a.adapter))


if __name__ == "__main__":
    main()
