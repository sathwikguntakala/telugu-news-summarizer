"""Load the base model (4-bit on a GPU) with or without a LoRA adapter."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.eos_token_id is None:
        raise ValueError(f"{name} has no end-of-text token, so generation could never stop")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(name: str, four_bit: bool = True):
    kwargs = {}
    dtype = torch.float32
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["device_map"] = {"": 0}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)


def load_for_inference(name: str, adapter: str | None = None, four_bit: bool = True):
    model = load_base(name, four_bit)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.config.use_cache = True
    return model.eval()


@torch.inference_mode()
def generate(model, tok, prompts: list[list[int]], max_new_tokens: int, batch_size: int = 8) -> list[str]:
    """Greedy decoding in batches, longest prompts first so memory errors show up early."""
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [""] * len(prompts)
    device = next(model.parameters()).device
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(prompts[i]) for i in idx)
        # Pad on the left: the next token must follow the prompt, not padding.
        ids = torch.tensor([[tok.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in idx], device=device)
        mask = torch.tensor([[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx], device=device)
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for i, seq in zip(idx, gen[:, width:].tolist()):
            text = tok.decode(seq, skip_special_tokens=True).strip()
            out[i] = text.split("\n")[0].strip()  # summaries are one paragraph
        print(f"  generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return out
