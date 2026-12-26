"""XL-Sum Telugu: download, clean, de-duplicate and turn into prompts."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

REPO = "csebuetnlp/xlsum"
# The dataset's own loading script no longer runs in recent `datasets` versions,
# so the Parquet conversion hosted in the same repository is read directly.
REVISION = "refs/convert/parquet"
SPLITS = ("train", "validation", "test")

PROMPT = "వార్త:\n{text}\n\nసారాంశం:\n"  # "News: ... Summary:"
TELUGU = re.compile(r"[\u0C00-\u0C7F]")


def normalise(s: str) -> str:
    """NFC form, no zero-width space or BOM, single spaces.

    ZWNJ and ZWJ (U+200C/D) stay: they change how Telugu letters join.
    """
    s = unicodedata.normalize("NFC", s).replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", s).strip()


def telugu_share(s: str) -> float:
    """Share of letters (vowel signs included) that are in the Telugu script."""
    letters = [c for c in s if unicodedata.category(c)[0] in "LM"]
    return sum(bool(TELUGU.match(c)) for c in letters) / len(letters) if letters else 0.0


def is_good(row: dict) -> bool:
    text, summary = row["text"], row["summary"]
    return (len(summary.split()) >= 5 and len(text.split()) >= 40
            and len(summary) < 0.5 * len(text)
            and telugu_share(text) > 0.7 and telugu_share(summary) > 0.7)


def clean_splits(raw: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict]:
    """Normalise, filter, and drop training rows that also appear in val/test.

    Splits are processed test first, so a duplicate is always removed from
    training and the test set stays complete.
    """
    seen: set[str] = set()
    out, stats = {}, {}
    for split in ("test", "validation", "train"):
        rows, bad, dup = [], 0, 0
        for r in raw[split]:
            row = {"id": r["id"], "text": normalise(r["text"]), "summary": normalise(r["summary"])}
            if not is_good(row):
                bad += 1
                continue
            keys = {hashlib.md5(row[k].encode()).hexdigest() for k in ("text", "summary")}
            if keys & seen:
                dup += 1
                continue
            seen |= keys
            rows.append(row)
        out[split] = rows
        stats[split] = {"raw": len(raw[split]), "kept": len(rows), "filtered": bad, "duplicates": dup}
    return out, stats


def download() -> dict[str, list[dict]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    raw = {}
    for split in SPLITS:
        path = hf_hub_download(REPO, f"telugu/{split}/0000.parquet", repo_type="dataset", revision=REVISION)
        raw[split] = pd.read_parquet(path, columns=["id", "text", "summary"]).to_dict("records")
    return raw


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def encode_prompt(tokenizer, text: str, max_prompt: int) -> list[int]:
    """Build the prompt, cutting only the article when it is too long.

    Cutting the finished prompt instead would remove the closing "Summary:"
    cue, and the model would no longer know what it is being asked to do.
    """
    head, tail = PROMPT.split("{text}")
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    enc = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
    h, t = enc(head), enc(tail)
    room = max_prompt - len(bos) - len(h) - len(t)
    if room < 1:
        raise ValueError(f"max_prompt={max_prompt} is too small for the prompt template")
    return bos + h + enc(text)[:room] + t


def encode_example(tokenizer, row: dict, max_prompt: int, max_summary: int) -> dict:
    """Prompt + summary + EOS. Prompt labels are -100, so only the summary is learned."""
    prompt = encode_prompt(tokenizer, row["text"], max_prompt)
    target = tokenizer(row["summary"], add_special_tokens=False)["input_ids"][: max_summary - 1]
    target = target + [tokenizer.eos_token_id]
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def main() -> None:
    splits, stats = clean_splits(download())
    for name, rows in splits.items():
        write_jsonl(rows, f"data/{name}.jsonl")
    Path("results").mkdir(exist_ok=True)
    Path("results/data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
