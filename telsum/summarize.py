"""Summarise one Telugu article from a text file.

    python -m telsum.summarize article.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import encode_prompt, normalise
from .model import generate, load_for_inference, load_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--config", default="configs/sarvam-1.json")
    p.add_argument("--adapter", default=None)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    text = normalise(Path(a.file).read_text(encoding="utf-8"))
    if not text:
        p.error("the file is empty")
    tok = load_tokenizer(cfg["base_model"])
    model = load_for_inference(cfg["base_model"], a.adapter or f"runs/{Path(a.config).stem}/adapter", cfg["four_bit"])
    print(generate(model, tok, [encode_prompt(tok, text, cfg["max_prompt"])], cfg["max_summary"])[0])


if __name__ == "__main__":
    main()
