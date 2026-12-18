"""Real SFT Instruction, Math (GSM8K), and Code Datasets with Exact Prompt Loss Masking."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import HolonomyTokenizer


def load_sft_records(
    dataset_name: str,
    max_samples: int = 20000,
    local_jsonl: str | None = None,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Return (train_records, val_records) where each record has keys: instruction, input, output."""
    rng = random.Random(seed)

    if dataset_name == "synthetic_sft":
        # Clean offline SFT benchmark covering arithmetic reasoning, code swaps, and Q&A
        records = []
        for i in range(min(max_samples, 600)):
            a = rng.randint(1, 20)
            b = rng.randint(1, 20)
            c = rng.randint(1, 10)
            if i % 3 == 0:
                ans = a + b * c
                records.append({
                    "instruction": f"Solve step by step: What is {a} + {b} * {c}?",
                    "input": "",
                    "output": f"First multiply {b} * {c} = {b * c}. Then add {a} + {b * c} = {ans}.\n#### {ans}",
                })
            elif i % 3 == 1:
                records.append({
                    "instruction": f"Trace Python code: x = {a}; y = {b}; x, y = y, x; x = x + {c}. What is x?",
                    "input": "",
                    "output": f"After swap, x = {b} and y = {a}. Adding {c} gives x = {b + c}.\n#### {b + c}",
                })
            else:
                records.append({
                    "instruction": "Explain in one sentence why non-Abelian rotations preserve order.",
                    "input": "",
                    "output": "Non-Abelian rotations do not commute (AB != BA), so applying operations in different orders leads to distinct states.",
                })
        rng.shuffle(records)
        split = int(0.85 * len(records))
        return records[:split], records[split:]

    if dataset_name == "local_jsonl":
        if not local_jsonl:
            raise ValueError("--sft-path required when --sft-dataset local_jsonl")
        records = [json.loads(line) for line in Path(local_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        rng.shuffle(records)
        records = records[:max_samples]
        split = max(1, int(0.92 * len(records)))
        return records[:split], records[split:]

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` (`pip install datasets`) to load real SFT benchmarks.") from exc

    def _load_one(name: str, limit: int) -> tuple[list[dict], list[dict]]:
        if name == "alpaca_cleaned":
            ds = load_dataset("yahma/alpaca-cleaned", split="train")
            recs = [{"instruction": r["instruction"], "input": r.get("input", ""), "output": r["output"]} for r in ds]
            rng.shuffle(recs)
            recs = recs[:limit]
            sp = max(1, int(0.95 * len(recs)))
            return recs[:sp], recs[sp:]
        if name == "gsm8k":
            tr = load_dataset("openai/gsm8k", "main", split="train")
            te = load_dataset("openai/gsm8k", "main", split="test")
            tr_r = [{"instruction": f"Solve step by step:\n{r['question']}", "input": "", "output": r["answer"]} for r in tr][:limit]
            te_r = [{"instruction": f"Solve step by step:\n{r['question']}", "input": "", "output": r["answer"]} for r in te][:500]
            return tr_r, te_r
        if name == "code_alpaca":
            ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
            recs = [{"instruction": r["instruction"], "input": r.get("input", ""), "output": r["output"]} for r in ds]
            rng.shuffle(recs)
            recs = recs[:limit]
            sp = max(1, int(0.95 * len(recs)))
            return recs[:sp], recs[sp:]
        raise ValueError(f"Unknown SFT dataset: {name}")

    if dataset_name == "sft_mix":
        per = max(1000, max_samples // 3)
        tr1, va1 = _load_one("alpaca_cleaned", per)
        tr2, va2 = _load_one("gsm8k", per)
        tr3, va3 = _load_one("code_alpaca", per)
        tr_all = tr1 + tr2 + tr3
        va_all = va1[:200] + va2[:200] + va3[:200]
        rng.shuffle(tr_all)
        return tr_all, va_all

    return _load_one(dataset_name, max_samples)


class SFTDataset(Dataset):
    """Prompt-masked SFT dataset."""

    def __init__(self, records: list[dict], tokenizer: HolonomyTokenizer, max_seq_len: int = 1024) -> None:
        self.items: list[tuple[list[int], list[int]]] = []
        for r in records:
            ids, lbls = tokenizer.format_sft_example(
                instruction=r["instruction"],
                response=r["output"],
                input_text=r.get("input", ""),
                max_seq_len=max_seq_len,
            )
            # Keep only examples with at least 2 supervised response tokens
            if sum(1 for x in lbls if x != -100) >= 2:
                self.items.append((ids, lbls))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.items[idx]


def make_sft_collator(pad_id: int, pad_to_multiple: int = 16):
    def collate(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        if pad_to_multiple > 1:
            max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
        B = len(batch)
        ids_t = torch.full((B, max_len), pad_id, dtype=torch.long)
        lbl_t = torch.full((B, max_len), -100, dtype=torch.long)
        for i, (ids, lbls) in enumerate(batch):
            L = len(ids)
            ids_t[i, :L] = torch.tensor(ids, dtype=torch.long)
            lbl_t[i, :L] = torch.tensor(lbls, dtype=torch.long)
        return ids_t, lbl_t

    return collate
