"""QLoRA fine-tuning.

    python -m telsum.train --config configs/sarvam-1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, set_seed

from .data import encode_example, read_jsonl
from .model import load_base, load_tokenizer


class Summaries(Dataset):
    def __init__(self, rows, tok, cfg):
        self.items = [encode_example(tok, r, cfg["max_prompt"], cfg["max_summary"]) for r in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Collator:
    """Pad on the right to the longest example in the batch."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        width = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (width - len(seq))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
        }


def train(cfg: dict, data_dir: str = "data", out: str = "runs/sarvam-1", resume: bool = False) -> dict:
    set_seed(cfg["seed"])
    tok = load_tokenizer(cfg["base_model"])
    train_rows = read_jsonl(f"{data_dir}/train.jsonl")[: cfg.get("max_train")]
    val_rows = read_jsonl(f"{data_dir}/validation.jsonl")[: cfg.get("max_val")]

    model = load_base(cfg["base_model"], cfg["four_bit"])
    model.config.use_cache = False
    if cfg["four_bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"],
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=out, seed=cfg["seed"], num_train_epochs=cfg["epochs"], learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
        warmup_steps=cfg["warmup_steps"], lr_scheduler_type="cosine", weight_decay=0.01, max_grad_norm=1.0,
        logging_steps=cfg["logging_steps"], eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["eval_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        bf16=bf16, fp16=cuda and not bf16, use_cpu=not cuda, report_to="none",
        prediction_loss_only=True, remove_unused_columns=False, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=Summaries(train_rows, tok, cfg),
                      eval_dataset=Summaries(val_rows, tok, cfg), data_collator=Collator(tok.pad_token_id))
    trainer.train(resume_from_checkpoint=resume or None)

    final = Path(out) / "adapter"
    model.save_pretrained(final)
    tok.save_pretrained(final)
    history = trainer.state.log_history
    report = {"base_model": cfg["base_model"], "train_examples": len(train_rows),
              "best_val_loss": round(trainer.state.best_metric, 4), "steps": trainer.state.global_step,
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None}
    (Path(out) / "train_report.json").write_text(json.dumps({**report, "config": cfg, "history": history}, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/sarvam-1.json")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default=None, help="default: runs/<config name>")
    p.add_argument("--resume", action="store_true", help="continue from the last saved checkpoint")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    train(cfg, a.data, a.out or f"runs/{Path(a.config).stem}", a.resume)


if __name__ == "__main__":
    main()
