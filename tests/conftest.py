"""A toy setup that needs no downloads: a tiny tokenizer and a tiny random Llama."""
import pytest

SUBJECTS = ["విజయవాడ", "హైదరాబాద్", "గుంటూరు", "తిరుపతి", "వరంగల్", "కర్నూలు"]
EVENTS = ["భారీ వర్షాలు కురిశాయి", "కొత్త పాఠశాల ప్రారంభమైంది", "కూరగాయల ధరలు పెరిగాయి", "క్రీడా పోటీలు జరిగాయి"]


def make_rows(n=24):
    rows = []
    for i in range(n):
        s, e = SUBJECTS[i % 6], EVENTS[(i // 6) % 4]
        text = f"{s} నగరంలో ఈ రోజు {e}. " + f"ఈ విషయాన్ని అధికారులు {i + 1} గంటలకు తెలిపారు. " * 8
        rows.append({"id": str(i), "text": text.strip(), "summary": f"{s} నగరంలో ఈ రోజు {e}."})
    return rows


@pytest.fixture(scope="session")
def rows():
    return make_rows()


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from telsum.data import PROMPT

    path = tmp_path_factory.mktemp("tiny")
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    corpus = [r["text"] for r in make_rows()] + [PROMPT]
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<s>", "</s>"],
                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>").save_pretrained(path)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=t.get_vocab_size(), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        bos_token_id=0, eos_token_id=1, pad_token_id=1)).save_pretrained(path)
    return str(path)
