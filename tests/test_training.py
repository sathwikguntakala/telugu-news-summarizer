import json

import pytest

from telsum.data import encode_prompt, write_jsonl
from telsum.evaluate import compare, write_samples
from telsum.metrics import lead_sentences
from telsum.model import generate, load_for_inference, load_tokenizer
from telsum.publish import model_card
from telsum.train import train

CFG = {
    "four_bit": False, "gradient_checkpointing": False, "seed": 0, "max_prompt": 160, "max_summary": 60,
    "lora_r": 32, "lora_alpha": 64, "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "epochs": 60, "lr": 0.004, "batch_size": 8, "grad_accum": 1, "warmup_steps": 5,
    "logging_steps": 50, "eval_steps": 60,
}


def test_generation_is_the_same_with_and_without_padding(tiny_model, rows):
    tok, model = load_tokenizer(tiny_model), load_for_inference(tiny_model, four_bit=False)
    prompts = [encode_prompt(tok, r["text"], n) for r, n in zip(rows, (60, 90, 130))]
    batched = generate(model, tok, prompts, 12, batch_size=3)
    assert batched == [generate(model, tok, [p], 12)[0] for p in prompts]


@pytest.mark.parametrize("four_bit", [False, True])
def test_full_run_before_and_after(tiny_model, rows, tmp_path, four_bit):
    """Train on toy news, then check the adapter really changed the summaries."""
    cfg = {**CFG, "base_model": tiny_model, "four_bit": four_bit, "gradient_checkpointing": four_bit}
    if four_bit:
        pytest.importorskip("bitsandbytes")
    write_jsonl(rows, tmp_path / "train.jsonl")
    write_jsonl(rows[:4], tmp_path / "validation.jsonl")
    report = train(cfg, str(tmp_path), str(tmp_path / "run"))
    assert (tmp_path / "run/adapter/adapter_config.json").exists()

    tok = load_tokenizer(tiny_model)
    prompts = [encode_prompt(tok, r["text"], cfg["max_prompt"]) for r in rows]
    outputs = {"first sentence": [lead_sentences(r["text"]) for r in rows]}
    for name, adapter in (("base model", None), ("fine-tuned", str(tmp_path / "run/adapter"))):
        outputs[name] = generate(load_for_inference(tiny_model, adapter, four_bit), tok, prompts, 60)
    result = compare(rows, outputs)
    assert result["gains_95ci"]["fine-tuned vs base model"]["chrf"]["low"] > 20, (report, result["scores"])

    write_samples(rows, outputs, tmp_path / "samples.md", 2)
    assert "fine-tuned" in (tmp_path / "samples.md").read_text(encoding="utf-8")
    card = model_card({"base_model": "x/y", **result}, "me/demo")
    assert str(result["scores"]["fine-tuned"]["chrf"]) in card
    json.dumps(result)
