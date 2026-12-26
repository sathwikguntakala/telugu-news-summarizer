"""Copy the measured scores into README.md, so the table can't drift from the data.

    python -m telsum.readme
"""
import json
import re
from pathlib import Path

START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(m: dict) -> str:
    rows = [f"| {n} | {v['chrf']} | {v['rouge1']} | {v['rouge2']} | {v['rougeL']} | {v['invented_number']}% |"
            for n, v in m["scores"].items()]
    gains = [f"- {name}: chrF {g['chrf']['gain']:+} (95% interval {g['chrf']['low']:+} to {g['chrf']['high']:+})"
             for name, g in m["gains_95ci"].items()]
    return "\n".join([f"`{m['base_model']}`, {m['examples']} held-out test articles.", "",
                      "| System | chrF | ROUGE-1 | ROUGE-2 | ROUGE-L | Invented numbers |", "|---|---|---|---|---|---|",
                      *rows, "", *gains, "", "Unedited examples: [results/samples.md](results/samples.md)"])


def update(readme: str, block: str) -> str:
    if START not in readme or END not in readme:
        raise ValueError("results markers not found in README.md")
    return re.sub(f"{START}.*?{END}", lambda _: f"{START}\n{block}\n{END}", readme, flags=re.S)


if __name__ == "__main__":
    path = Path("README.md")
    metrics = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    path.write_text(update(path.read_text(encoding="utf-8"), results_block(metrics)), encoding="utf-8")
    print("README.md updated")
