# Telugu News Summarizer

Fine-tunes a small open language model to write one-paragraph summaries of Telugu news, on a single 8 GB GPU.

## Why this project

Most small models handle English far better than Telugu. This project measures how much QLoRA fine-tuning can close that gap on one concrete task, and compares the result with a baseline that is hard to beat for news: the article's own first sentence.

## Results

<!-- results:start -->
The full training run has not been done yet. After steps 1 to 4 below, `python -m telsum.readme` fills this section with the measured scores.
<!-- results:end -->

## How it works

```mermaid
flowchart LR
    A[XL-Sum Telugu] --> B[Clean and<br/>de-duplicate]
    B --> C[Prompt + summary<br/>only the summary is learned]
    C --> D[QLoRA<br/>4-bit base model + LoRA]
    D --> E[Evaluate on test set]
    F[First sentence] --> E
    G[Base model] --> E
    E --> H[README table,<br/>model card]
```

- **Model:** [sarvamai/sarvam-1](https://huggingface.co/sarvamai/sarvam-1), a small base model built for ten Indian languages including Telugu.
- **Data:** the Telugu part of [XL-Sum](https://huggingface.co/datasets/csebuetnlp/xlsum), BBC articles with professionally written summaries: 10,421 train, 1,302 validation and 1,302 test before cleaning.
- **Training:** the base model is frozen in 4-bit form and only small LoRA matrices are trained.

### Details that matter

| Problem | What this project does |
|---|---|
| The common `rouge_score` package drops every non-English letter, so Telugu scores 0 | ROUGE is implemented on Unicode words and tested against `rouge_score` on English |
| Telugu words take many suffixes, so whole-word matching is harsh | chrF, a character-level score, is the main metric |
| Cutting a long prompt can remove the "Summary:" cue | Only the article text is cut |
| The same article can appear in train and test | Duplicates are removed from training, never from the test set |
| Fluent summaries can still be wrong | A simple check counts summaries that state a number missing from the article |

## Run it

You need Python 3.10+ and an NVIDIA GPU with 8 GB of memory.

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows; on Linux: source .venv/bin/activate
```

Install PyTorch with CUDA first, using the command from https://pytorch.org/get-started/locally/, because on Windows a plain `pip install torch` gives the CPU version. Then:

```bash
pip install -r requirements.txt

# 1. Download and clean the data
python -m telsum.data

# 2. Short test on 400 articles, to check your GPU setup
python -m telsum.train --config configs/quick-test.json

# 3. Full training (add --resume to continue after an interruption)
python -m telsum.train --config configs/sarvam-1.json

# 4. Compare before and after, then update this README
python -m telsum.evaluate --config configs/sarvam-1.json --limit 300
python -m telsum.readme

# Summarise your own article
python -m telsum.summarize article.txt
```

If you run out of GPU memory, set `batch_size` to 1 and `grad_accum` to 16 in the config.

### Publish the model

```bash
hf auth login
python -m telsum.publish --repo <your-username>/telugu-news-summarizer
```

The upload is private unless you add `--public`. The model card is written from `results/metrics.json`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests need no downloads. They build a tiny random model, train it on toy Telugu sentences (with and without 4-bit) and check that the adapter improves the summaries.

## Limits

- Trained on BBC news style, so other kinds of text may work poorly.
- The number check catches only one kind of mistake. Read a summary against its article before relying on it.
- Long articles are cut, so facts near the end can be missed.

## Author

Made by **Sathwik Guntakala**. [GitHub](https://github.com/sathwikguntakala) · [LinkedIn](https://www.linkedin.com/in/sathwik-guntakala-226213411) · [Portfolio](https://sathwik-guntakala.netlify.app/)

## License

The code is MIT licensed. The data is CC BY-NC-SA 4.0 and Sarvam-1 has its own non-commercial license, so a model trained with this project is for **non-commercial use only**.

XL-Sum: Hasan et al., *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*, Findings of ACL 2021.
