"""Real Base Pretraining Datasets (FineWeb-Edu, WikiText-103, TinyStories, Python Code, Mix)
backed by zero-copy uint16/uint32 numpy memmap shards for fast multi-GPU DDP training.

Features:
  - Direct Parquet streaming via `requests` + `pyarrow` (ONLY 2 HTTP requests for 600M tokens ->
    immune to HuggingFace / hf-mirror 429 API rate limits & requires NO `datasets` package!).
  - Automatic fallback to `datasets.load_dataset(..., streaming=True)` for other corpora.
  - Streaming chunked binary flushing (< 100 MB RAM even for 1B+ tokens!).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import HolonomyTokenizer

_DIRECT_PARQUET_URLS = {
    "fineweb_edu": [
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet",
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/001_00000.parquet",
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/002_00000.parquet",
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/003_00000.parquet",
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/004_00000.parquet",
        "datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/005_00000.parquet",
    ],
    "python_code": [
        "datasets/iamtarun/python_code_instructions_18k_alpaca/resolve/main/data/train-00000-of-00001-8b6e212f3e1ece96.parquet",
    ],
}


def _download_file(url: str, dst: Path) -> Path:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024 * 1024:
        print(f"  [Cache] Reusing existing {dst.name} ({dst.stat().st_size / (1024**2):.1f} MB)", flush=True)
        return dst

    headers = {}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"

    tmp = dst.with_suffix(".part")
    print(f"  [Download] {url} -> {dst.name} ...", flush=True)
    t0 = time.perf_counter()
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        next_rep = 100 * 1024 * 1024
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if done >= next_rep:
                    dt = max(time.perf_counter() - t0, 1e-3)
                    spd = (done / (1024**2)) / dt
                    pct = f" ({100.0 * done / total:4.1f}%)" if total > 0 else ""
                    print(f"    downloaded {done / (1024**2):7.1f} MB{pct} | {spd:5.1f} MB/s", flush=True)
                    next_rep += 100 * 1024 * 1024
    tmp.replace(dst)
    dt = max(time.perf_counter() - t0, 1e-3)
    print(f"  [Download OK] {dst.name}: {dst.stat().st_size / (1024**2):.1f} MB in {dt:.1f}s", flush=True)
    return dst


def _iter_direct_parquet(dataset_name: str, cache_dir: Path) -> Iterator[str]:
    import pyarrow.parquet as pq

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    rel_urls = _DIRECT_PARQUET_URLS[dataset_name]

    for idx, rel in enumerate(rel_urls):
        url = f"{endpoint}/{rel}"
        local_p = _download_file(url, cache_dir / f"{dataset_name}_{idx:03d}.parquet")
        pf = pq.ParquetFile(local_p)
        if dataset_name == "fineweb_edu":
            for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
                for txt in batch.column("text").to_pylist():
                    if txt:
                        yield txt
        elif dataset_name == "python_code":
            for batch in pf.iter_batches(batch_size=2048, columns=["instruction", "output"]):
                ins_list = batch.column("instruction").to_pylist()
                out_list = batch.column("output").to_pylist()
                for ins, out in zip(ins_list, out_list):
                    if out:
                        yield f"# Task: {ins or ''}\n{out}\n"


def _iter_hf_texts(dataset_name: str, code_every: int = 8, cache_dir: Path | None = None) -> Iterator[str]:
    # Prefer direct Parquet streaming for fineweb_edu / python_code / general_code_mix (immune to 429 API limits!)
    if cache_dir is not None and dataset_name in ("fineweb_edu", "python_code", "general_code_mix"):
        try:
            import pyarrow.parquet  # noqa: F401
            import requests  # noqa: F401
            has_direct = True
        except ImportError:
            has_direct = False

        if has_direct:
            if dataset_name in ("fineweb_edu", "python_code"):
                yield from _iter_direct_parquet(dataset_name, cache_dir)
                return
            if dataset_name == "general_code_mix":
                it_code = iter(_iter_direct_parquet("python_code", cache_dir))
                # Pre-load compact 11 MB python_code list (~18K rows) once for instant interleaving
                code_docs = list(it_code)
                c_ptr = 0
                i = 0
                for web_txt in _iter_direct_parquet("fineweb_edu", cache_dir):
                    i += 1
                    if code_docs and i % code_every == 0:
                        yield code_docs[c_ptr % len(code_docs)]
                        c_ptr += 1
                    yield web_txt
                return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install `pyarrow requests` (recommended) or `datasets` to download HuggingFace corpora, "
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
            if i % code_every == 0:
                try:
                    yield next(it_code)
                    continue
                except StopIteration:
                    it_code = iter(_iter_hf_texts("python_code"))
            yield next(it_web)
    else:
        raise ValueError(f"Unsupported HF pretraining dataset: {dataset_name}")


def _split_streamed_bin(tmp_bin: Path, train_bin: Path, val_bin: Path, n_total: int, n_val: int, np_dtype) -> None:
    """Copy streamed binary file into train.bin and val.bin in 32 MB chunks (<64 MB RAM)."""
    itemsize = np.dtype(np_dtype).itemsize
    n_train = n_total - n_val
    chunk_bytes = 32 * 1024 * 1024

    with tmp_bin.open("rb") as src:
        rem = n_train * itemsize
        with train_bin.open("wb") as f_tr:
            while rem > 0:
                data = src.read(min(chunk_bytes, rem))
                if not data:
                    break
                f_tr.write(data)
                rem -= len(data)
        rem = n_val * itemsize
        with val_bin.open("wb") as f_va:
            while rem > 0:
                data = src.read(min(chunk_bytes, rem))
                if not data:
                    break
                f_va.write(data)
                rem -= len(data)

    tmp_bin.unlink(missing_ok=True)


def prepare_pretrain_shards(
    dataset_name: str,
    out_dir: str | Path,
    tokenizer: HolonomyTokenizer,
    max_tokens: int = 100_000_000,
    val_ratio: float = 0.02,
    local_path: str | None = None,
) -> Path:
    """Tokenize and write train.bin / val.bin uint16/uint32 shards + meta.json with <100 MB RAM!"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "meta.json"

    dtype_str = "uint16" if tokenizer.vocab_size <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32
    eos = tokenizer.special.eos_id

    if dataset_name == "synthetic":
        rng = np.random.default_rng(42)
        n_tok = min(max_tokens, 400_000)
        templates = [
            "def solve(x, y):\n    a = (x + y) % 16\n    x, y = y, a\n    return x\n",
            "In gauge theory, parallel transport around a closed loop yields holonomy.\n",
            "for i in range(4):\n    state = rotate(state, step=i)\nprint(state)\n",
            "The model tracks variables accurately across long contexts without forgetting.\n",
        ]
        buf: list[int] = []
        while len(buf) < n_tok:
            t = templates[int(rng.integers(0, len(templates)))]
            buf.extend(tokenizer.encode(t))
            buf.append(eos)
        arr = np.array(buf[:n_tok], dtype=np_dtype)
        n_total = len(arr)
        n_val = min(max(4096, int(n_total * val_ratio)), n_total // 5)
        arr[:-n_val].tofile(out / "train.bin")
        arr[-n_val:].tofile(out / "val.bin")
        n_train = n_total - n_val
    elif dataset_name == "local":
        if not local_path:
            raise ValueError("--data-path required for dataset='local'")
        text = Path(local_path).read_text(encoding="utf-8", errors="ignore")
        ids = tokenizer.encode(text)[:max_tokens]
        arr = np.array(ids, dtype=np_dtype)
        n_total = len(arr)
        n_val = min(max(4096, int(n_total * val_ratio)), n_total // 5)
        arr[:-n_val].tofile(out / "train.bin")
        arr[-n_val:].tofile(out / "val.bin")
        n_train = n_total - n_val
    else:
        raw_cache = out / "_raw_parquet"
        tmp_bin = out / "_stream_all.bin"
        flush_every = 2_000_000
        report_every = max(5_000_000, max_tokens // 20)
        next_report = report_every
        buf = []
        n_total = 0
        t0 = time.perf_counter()

        code_every = 8 if max_tokens >= 300_000_000 else 3
        with tmp_bin.open("wb") as f_out:
            for txt in _iter_hf_texts(dataset_name, code_every=code_every, cache_dir=raw_cache):
                toks = tokenizer.encode(txt)
                toks.append(eos)
                need = max_tokens - (n_total + len(buf))
                if len(toks) >= need:
                    buf.extend(toks[:need])
                    np.asarray(buf, dtype=np_dtype).tofile(f_out)
                    n_total += len(buf)
                    buf.clear()
                    break
                buf.extend(toks)
                if len(buf) >= flush_every:
                    np.asarray(buf, dtype=np_dtype).tofile(f_out)
                    n_total += len(buf)
                    buf.clear()
                    if n_total >= next_report:
                        dt = time.perf_counter() - t0
                        rate = n_total / max(dt, 1e-3)
                        pct = 100.0 * n_total / max_tokens
                        print(f"  [Stream] {n_total:>11,} / {max_tokens:,} tokens ({pct:5.1f}%) | {rate/1e6:.2f}M tok/s | {dt:.0f}s", flush=True)
                        next_report += report_every
            if buf:
                np.asarray(buf, dtype=np_dtype).tofile(f_out)
                n_total += len(buf)
                buf.clear()

        n_val = min(max(4096, int(n_total * val_ratio)), n_total // 5)
        n_train = n_total - n_val
        print(f"  [Split] Splitting {n_total:,} tokens -> train={n_train:,}, val={n_val:,}...", flush=True)
        _split_streamed_bin(tmp_bin, out / "train.bin", out / "val.bin", n_total, n_val, np_dtype)
        # Clean temporary raw parquet cache so only compact uint16 train.bin / val.bin remain
        shutil.rmtree(raw_cache, ignore_errors=True)

    meta = {
        "dataset": dataset_name,
        "tokenizer": tokenizer.name,
        "byte_level": tokenizer.byte_level,
        "hf_tokenizer": tokenizer.hf_tokenizer,
        "vocab_size": tokenizer.vocab_size,
        "dtype": dtype_str,
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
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
