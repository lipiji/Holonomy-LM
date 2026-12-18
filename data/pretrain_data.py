"""Real Base Pretraining Datasets (FineWeb-Edu, WikiText-103, TinyStories, Python Code, Mix)
backed by zero-copy uint16 numpy memmap shards for fast multi-GPU DDP training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import HolonomyTokenizer


def _iter_hf_texts(dataset_name: str) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install `datasets` (`pip install datasets tiktoken`) to download real HuggingFace corpora, "
            "or use `--dataset local --data-path <file.txt>` / `--dataset synthetic`."
        ) from exc

    if dataset_name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds:
            if row.get("text"):
                yield row["text"]
    elif dataset_name == "wikitext103":
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        for row in ds:
            if row.get("text") and row["text"].strip():
                yield row["text"]
    elif dataset_name == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        for row in ds:
            if row.get("text"):
                yield row["text"]
    elif dataset_name == "python_code":
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds:
            out = row.get("output", "")
            ins = row.get("instruction", "")
            if out:
                yield f"# Task: {ins}\n{out}\n"
    elif dataset_name == "general_code_mix":
        it_web = iter(_iter_hf_texts("fineweb_edu"))
        it_code = iter(_iter_hf_texts("python_code"))
        i = 0
        while True:
            i += 1
            if i % 3 == 0:
                try:
                    yield next(it_code)
                    continue
                except StopIteration:
                    it_code = iter(_iter_hf_texts("python_code"))
            yield next(it_web)
    else:
        raise ValueError(f"Unsupported HF pretraining dataset: {dataset_name}")


def prepare_pretrain_shards(
    dataset_name: str,
    out_dir: str | Path,
    tokenizer: HolonomyTokenizer,
    max_tokens: int = 100_000_000,
    val_ratio: float = 0.02,
    local_path: str | None = None,
) -> Path:
    """Tokenize and write train.bin / val.bin uint16 shards + meta.json once for all models."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "meta.json"

    dtype_str = "uint16" if tokenizer.vocab_size <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32

    if dataset_name == "synthetic":
        rng = np.random.default_rng(42)
        n_tok = min(max_tokens, 400_000)
        # Mix realistic repeating structured code/language templates + random variation
        templates = [
            "def solve(x, y):\n    a = (x + y) % 16\n    x, y = y, a\n    return x\n",
            "In gauge theory, parallel transport around a closed loop yields holonomy.\n",
            "for i in range(4):\n    state = rotate(state, step=i)\nprint(state)\n",
            "The model tracks variables accurately across long contexts without forgetting.\n",
        ]
        buf: list[int] = []
        eos = tokenizer.special.eos_id
        while len(buf) < n_tok:
            t = templates[int(rng.integers(0, len(templates)))]
            buf.extend(tokenizer.encode(t))
            buf.append(eos)
        arr = np.array(buf[:n_tok], dtype=np_dtype)
    elif dataset_name == "local":
        if not local_path:
            raise ValueError("--data-path required for dataset='local'")
        text = Path(local_path).read_text(encoding="utf-8", errors="ignore")
        ids = tokenizer.encode(text)[:max_tokens]
        arr = np.array(ids, dtype=np_dtype)
    else:
        buf = []
        eos = tokenizer.special.eos_id
        for txt in _iter_hf_texts(dataset_name):
            buf.extend(tokenizer.encode(txt))
            buf.append(eos)
            if len(buf) >= max_tokens:
                break
        arr = np.array(buf[:max_tokens], dtype=np_dtype)

    n_total = len(arr)
    n_val = max(4096, int(n_total * val_ratio))
    n_val = min(n_val, n_total // 5)
    train_arr = arr[:-n_val]
    val_arr = arr[-n_val:]

    train_arr.tofile(out / "train.bin")
    val_arr.tofile(out / "val.bin")

    meta = {
        "dataset": dataset_name,
        "tokenizer": tokenizer.name,
        "byte_level": tokenizer.byte_level,
        "hf_tokenizer": tokenizer.hf_tokenizer,
        "vocab_size": tokenizer.vocab_size,
        "dtype": dtype_str,
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


class MemmapLMDataset(Dataset):
    """Zero-copy uint16/uint32 memmap dataset returning (input_ids, labels) of length `seq_len`.

    Lazily opens memmap per DataLoader worker for 100% fork/spawn multi-worker safety.
    """

    def __init__(self, bin_path: str | Path, seq_len: int, stride: int | None = None, dtype: str | None = None) -> None:
        super().__init__()
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        if dtype is None:
            meta_p = self.bin_path.parent / "meta.json"
            if meta_p.exists():
                dtype = json.loads(meta_p.read_text(encoding="utf-8")).get("dtype", "uint16")
            else:
                dtype = "uint16"
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        itemsize = np.dtype(self.np_dtype).itemsize
        self.n_tokens = self.bin_path.stat().st_size // itemsize
        self.n_samples = max(1, (self.n_tokens - seq_len - 1) // self.stride)
        self._mm: np.memmap | None = None

    def _get_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        return self._mm

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mm = self._get_mm()
        start = (idx * self.stride) % max(1, self.n_tokens - self.seq_len - 1)
        chunk = np.asarray(mm[start : start + self.seq_len], dtype=np.int64)
        ids = torch.from_numpy(chunk)
        return ids, ids.clone()
