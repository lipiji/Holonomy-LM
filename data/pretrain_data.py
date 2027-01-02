"""Real Base Pretraining Datasets (FineWeb-Edu, WikiText-103, TinyStories, Python Code, Mix)
backed by zero-copy uint16/uint32 numpy memmap shards for fast multi-GPU DDP training.

Features:
  - Direct Parquet streaming via `requests` + `pyarrow` (ONLY 2 HTTP requests for 600M tokens ->
    immune to HuggingFace / hf-mirror 429 API rate limits & requires NO `datasets` package!).
  - Automatic fallback to `datasets.load_dataset(..., streaming=True)` for other corpora.
  - Streaming chunked binary flushing (< 100 MB RAM even for 1B+ tokens!).
"""

from __future__ import annotations

import hashlib
import json
import math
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
    "wikitext103_val": [
        "datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet",
        "datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet",
    ],
    "wikitext103": [
        "datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ],
}

# Verified Aliyun China CDN mirrors on ModelScope (cdn-lfs-cn-1.modelscope.cn, zero overseas Xet redirects!)
_MODELSCOPE_PARQUET_URLS = {
    "fineweb_edu": [
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/000_00000.parquet",
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/001_00000.parquet",
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/002_00000.parquet",
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/003_00000.parquet",
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/004_00000.parquet",
        "https://modelscope.cn/datasets/AI-ModelScope/fineweb-edu/resolve/master/sample/10BT/005_00000.parquet",
    ],
    "wikitext103_val": [
        "https://modelscope.cn/datasets/Salesforce/wikitext/resolve/master/wikitext-103-raw-v1/validation-00000-of-00001.parquet",
        "https://modelscope.cn/datasets/Salesforce/wikitext/resolve/master/wikitext-103-raw-v1/test-00000-of-00001.parquet",
    ],
    "wikitext103": [
        "https://modelscope.cn/datasets/Salesforce/wikitext/resolve/master/wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "https://modelscope.cn/datasets/Salesforce/wikitext/resolve/master/wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ],
}


def _build_candidate_urls(dataset_name: str, idx: int, rel_path: str) -> list[str]:
    """Build ordered multi-mirror candidate URLs (prioritizes ModelScope CN CDN when using China mirrors)."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    use_ms_env = os.environ.get("USE_MODELSCOPE_MIRROR", "auto").lower()
    is_cn_mirror = ("hf-mirror" in endpoint) or ("sufy" in endpoint) or (use_ms_env in ("1", "true", "yes"))

    urls: list[str] = []
    ms_list = _MODELSCOPE_PARQUET_URLS.get(dataset_name)
    ms_url = ms_list[idx] if (ms_list and idx < len(ms_list)) else None

    if is_cn_mirror and ms_url and use_ms_env not in ("0", "false", "no"):
        urls.append(ms_url)
    urls.append(f"{endpoint}/{rel_path}")
    for alt_ep in ("https://hf-cdn.sufy.com", "https://hf-mirror.com", "https://huggingface.co"):
        cand = f"{alt_ep}/{rel_path}"
        if cand not in urls:
            urls.append(cand)
    if ms_url and ms_url not in urls and use_ms_env not in ("0", "false", "no"):
        urls.append(ms_url)
    return urls


def _download_file(url: str | list[str], dst: Path, max_retries: int = 10) -> Path:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 32 * 1024:
        print(f"  [Cache] Reusing existing {dst.name} ({dst.stat().st_size / (1024**2):.1f} MB)", flush=True)
        return dst

    cand_urls = [url] if isinstance(url, str) else list(url)
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    tmp = dst.with_suffix(".part")
    t0 = time.perf_counter()
    total = 0

    for attempt in range(1, max_retries + 1):
        cur_url = cand_urls[(attempt - 1) % len(cand_urls)]
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {}
        if hf_tok and ("modelscope.cn" not in cur_url):
            headers["Authorization"] = f"Bearer {hf_tok}"
        if done > 0:
            headers["Range"] = f"bytes={done}-"
            print(
                f"  [Resume {attempt}/{max_retries}] {dst.name} from {done / (1024**2):.1f} MB via {cur_url} ...",
                flush=True,
            )
        else:
            print(f"  [Download {attempt}/{max_retries}] {cur_url} -> {dst.name} ...", flush=True)

        try:
            with requests.get(cur_url, headers=headers, stream=True, timeout=(25, 90)) as r:
                if r.status_code == 416 and done > 32 * 1024:
                    break
                r.raise_for_status()
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                        total = int(cr.rsplit("/", 1)[-1])
                    else:
                        total = done + int(r.headers.get("Content-Length", 0))
                    mode = "ab"
                else:
                    done = 0
                    total = int(r.headers.get("Content-Length", 0))
                    mode = "wb"

                next_rep = ((done // (100 * 1024 * 1024)) + 1) * 100 * 1024 * 1024
                with tmp.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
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

            if total > 0 and done < total:
                raise IOError(f"Incomplete download: {done} < {total} bytes")
            break
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(20, 2 * attempt)
            print(f"  [Warn] Mirror interrupted ({type(exc).__name__}: {exc}); switching mirror in {wait_s}s ...", flush=True)
            time.sleep(wait_s)

    tmp.replace(dst)
    dt = max(time.perf_counter() - t0, 1e-3)
    print(f"  [Download OK] {dst.name}: {dst.stat().st_size / (1024**2):.1f} MB in {dt:.1f}s", flush=True)
    return dst


def _iter_direct_parquet(dataset_name: str, cache_dir: Path) -> Iterator[str]:
    import pyarrow.parquet as pq

    rel_urls = _DIRECT_PARQUET_URLS[dataset_name]

    for idx, rel in enumerate(rel_urls):
        urls = _build_candidate_urls(dataset_name, idx, rel)
        local_p = _download_file(urls, cache_dir / f"{dataset_name}_{idx:03d}.parquet")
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
        elif dataset_name in ("wikitext103", "wikitext103_val"):
            # Group WikiText-103 lines into full coherent Wikipedia articles (delimited by top-level `= Title =`)
            buf: list[str] = []
            for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
                for line in batch.column("text").to_pylist():
                    if not line:
                        continue
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
                        if buf:
                            yield "\n".join(buf) + "\n"
                            buf = []
                    buf.append(line.rstrip("\n"))
            if buf:
                yield "\n".join(buf) + "\n"


def _iter_hf_texts(dataset_name: str, code_every: int = 8, cache_dir: Path | None = None) -> Iterator[str]:
    # Prefer direct Parquet streaming (immune to 429 API limits & requires NO `datasets` package!)
    if cache_dir is not None and dataset_name in ("fineweb_edu", "python_code", "general_code_mix", "wikitext103", "wikitext103_val"):
        try:
            import pyarrow.parquet  # noqa: F401
            import requests  # noqa: F401
            has_direct = True
        except ImportError:
            has_direct = False

        if has_direct:
            if dataset_name in ("fineweb_edu", "python_code", "wikitext103", "wikitext103_val"):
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
    elif dataset_name in ("wikitext103", "wikitext103_val"):
        splits = ("validation", "test") if dataset_name == "wikitext103_val" else ("train",)
        for split in splits:
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split, streaming=True)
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


def _doc_hash(text: str) -> bytes:
    """128-bit deterministic content hash for strictly document-disjoint train/val splitting."""
    return hashlib.blake2b(text.strip().encode("utf-8", errors="ignore"), digest_size=16).digest()


def _is_val_hash(h: bytes, val_ratio: float) -> bool:
    """Deterministic hash routing: maps `val_ratio` fraction of unique documents to val (0 train/val overlap!)."""
    thresh = max(1, int(round(float(val_ratio) * (1 << 32))))
    return int.from_bytes(h[:4], "little") < thresh


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_disjoint_shards(shard_dir: str | Path) -> dict:
    """Verify exact whole-document disjointness between train.bin and val.bin (Reviewer P0 E2 check!)."""
    out = Path(shard_dir)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    np_dtype = np.uint16 if meta.get("dtype", "uint16") == "uint16" else np.uint32
    eos_id = int(meta.get("eos_id", 50259))

    def _extract_doc_hashes(bin_path: Path) -> tuple[set[bytes], int, int]:
        arr = np.memmap(bin_path, dtype=np_dtype, mode="r")
        eos_pos = np.flatnonzero(arr == eos_id)
        hashes: set[bytes] = set()
        n_docs = 0
        n_doc_toks = 0
        # A shard starts with the first document, not a leading EOS. Ignore a
        # possible truncated fragment after the last EOS.
        a = 0
        for end in eos_pos:
            b = int(end)
            if b > a:
                seg = np.asarray(arr[a:b], dtype=np_dtype)
                hashes.add(hashlib.blake2b(seg.tobytes(), digest_size=16).digest())
                n_docs += 1
                n_doc_toks += b - a
            a = b + 1
        return hashes, n_docs, n_doc_toks

    tr_hashes, n_tr_docs, _ = _extract_doc_hashes(out / "train.bin")
    va_hashes, n_va_docs, n_va_toks = _extract_doc_hashes(out / "val.bin")
    overlap = tr_hashes.intersection(va_hashes)
    return {
        "train_docs_checked": n_tr_docs,
        "val_docs_checked": n_va_docs,
        "val_doc_tokens_checked": n_va_toks,
        "exact_doc_overlap": len(overlap),
        "train_sha256": _sha256_file(out / "train.bin"),
        "val_sha256": _sha256_file(out / "val.bin"),
    }


def _iter_disjoint_source_docs(
    dataset_name: str,
    val_ratio: float,
    code_every: int = 8,
    cache_dir: Path | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield `(split, text)` where `split in ('train', 'val')` with ZERO train/val document overlap!

    Key guarantee (fixes Reviewer P0 E2):
      - Every unique document is routed deterministically by `_doc_hash(text)`.
      - Sub-corpora smaller than the target mix ratio (e.g., `python_code`) are split into strictly
        disjoint `code_train` and `code_val` pools FIRST; ONLY `code_train` may ever cycle, while
        `code_val` is emitted at most ONCE and NEVER enters `train.bin`!
    """
    if dataset_name == "general_code_mix":
        raw_code_iter = (
            _iter_direct_parquet("python_code", cache_dir)
            if (cache_dir is not None and _can_direct_parquet())
            else _iter_hf_texts("python_code")
        )
        code_train: list[str] = []
        code_val: list[str] = []
        seen_code: set[bytes] = set()
        for doc in raw_code_iter:
            h = _doc_hash(doc)
            if h in seen_code:
                continue
            seen_code.add(h)
            if _is_val_hash(h, val_ratio):
                code_val.append(doc)
            else:
                code_train.append(doc)

        web_iter = (
            _iter_direct_parquet("fineweb_edu", cache_dir)
            if (cache_dir is not None and _can_direct_parquet())
            else _iter_hf_texts("fineweb_edu")
        )
        seen_web_val: set[bytes] = set()
        tr_cnt = 0
        va_cnt = 0
        c_tr_ptr = 0
        c_va_ptr = 0
        for web_txt in web_iter:
            h = _doc_hash(web_txt)
            if _is_val_hash(h, val_ratio):
                if h in seen_web_val:
                    continue
                seen_web_val.add(h)
                va_cnt += 1
                if c_va_ptr < len(code_val) and va_cnt % code_every == 0:
                    yield ("val", code_val[c_va_ptr])
                    c_va_ptr += 1
                yield ("val", web_txt)
            else:
                tr_cnt += 1
                if code_train and tr_cnt % code_every == 0:
                    yield ("train", code_train[c_tr_ptr % len(code_train)])
                    c_tr_ptr += 1
                yield ("train", web_txt)
        return

    if dataset_name == "wikitext103_val":
        for doc in _iter_hf_texts("wikitext103_val", cache_dir=cache_dir):
            yield ("val", doc)
        return

    if dataset_name == "wikitext103" and cache_dir is not None and _can_direct_parquet():
        # Official WikiText-103 held-out validation + test -> val; official train -> train (zero overlap!)
        for doc in _iter_direct_parquet("wikitext103_val", cache_dir):
            yield ("val", doc)
        for doc in _iter_direct_parquet("wikitext103", cache_dir):
            yield ("train", doc)
        return

    seen_val: set[bytes] = set()
    for txt in _iter_hf_texts(dataset_name, code_every=code_every, cache_dir=cache_dir):
        h = _doc_hash(txt)
        if _is_val_hash(h, val_ratio):
            if h in seen_val:
                continue
            seen_val.add(h)
            yield ("val", txt)
        else:
            yield ("train", txt)


def _can_direct_parquet() -> bool:
    try:
        import pyarrow.parquet  # noqa: F401
        import requests  # noqa: F401
        return True
    except ImportError:
        return False


def prepare_pretrain_shards(
    dataset_name: str,
    out_dir: str | Path,
    tokenizer: HolonomyTokenizer,
    max_tokens: int = 100_000_000,
    val_ratio: float = 0.02,
    local_path: str | None = None,
) -> Path:
    """Tokenize and write strictly document-disjoint train.bin / val.bin shards + SHA-256 meta.json (<100 MB RAM!)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "meta.json"

    dtype_str = "uint16" if tokenizer.vocab_size <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32
    eos = tokenizer.special.eos_id
    train_bin = out / "train.bin"
    val_bin = out / "val.bin"

    n_train_docs = 0
    n_val_docs = 0

    if dataset_name == "synthetic":
        rng = np.random.default_rng(42)
        n_tok = min(max_tokens, 400_000)
        n_val_target = min(max(4096, int(n_tok * val_ratio)), n_tok // 5)
        n_train_target = n_tok - n_val_target
        train_templates = [
            "def solve_{k}(x, y):\n    a = (x + y + {k}) % 16\n    x, y = y, a\n    return x\n",
            "In gauge theory sample {k}, parallel transport around a loop yields holonomy.\n",
        ]
        val_templates = [
            "def eval_fn_{k}(u, v):\n    b = (u * 3 + v + {k}) % 16\n    return b ^ u\n",
            "Validation note {k}: disjoint documents never appear in training shards.\n",
        ]
        tr_buf: list[int] = []
        va_buf: list[int] = []
        k_id = 0
        while len(tr_buf) < n_train_target:
            t = train_templates[int(rng.integers(0, len(train_templates)))].format(k=k_id)
            tr_buf.extend(tokenizer.encode(t))
            tr_buf.append(eos)
            n_train_docs += 1
            k_id += 1
        while len(va_buf) < n_val_target:
            t = val_templates[int(rng.integers(0, len(val_templates)))].format(k=k_id)
            va_buf.extend(tokenizer.encode(t))
            va_buf.append(eos)
            n_val_docs += 1
            k_id += 1
        np.array(tr_buf[:n_train_target], dtype=np_dtype).tofile(train_bin)
        np.array(va_buf[:n_val_target], dtype=np_dtype).tofile(val_bin)
        n_train = n_train_target
        n_val = n_val_target
    elif dataset_name == "local":
        if not local_path:
            raise ValueError("--data-path required for dataset='local'")
        text = Path(local_path).read_text(encoding="utf-8", errors="ignore")
        ids = tokenizer.encode(text)[:max_tokens]
        arr = np.array(ids, dtype=np_dtype)
        n_total = len(arr)
        n_val = min(max(4096, int(n_total * val_ratio)), n_total // 5)
        arr[:-n_val].tofile(train_bin)
        arr[-n_val:].tofile(val_bin)
        n_train = n_total - n_val
    else:
        raw_cache = out.parent / "_shared_raw_parquet"
        flush_every = 2_000_000
        if dataset_name == "wikitext103_val":
            target_train = 0
            target_val = max_tokens
        else:
            target_val = min(max(16_384, int(max_tokens * val_ratio)), max_tokens // 5)
            target_train = max_tokens - target_val
        report_every = max(5_000_000, max_tokens // 20)
        next_report = report_every
        tr_buf = []
        va_buf = []
        n_train = 0
        n_val = 0
        t0 = time.perf_counter()

        code_every = 8 if max_tokens >= 300_000_000 else 3
        train_tmp = out / "train.bin.tmp"
        val_tmp = out / "val.bin.tmp"
        with train_tmp.open("wb") as f_tr, val_tmp.open("wb") as f_va:
            for split, txt in _iter_disjoint_source_docs(
                dataset_name, val_ratio=val_ratio, code_every=code_every, cache_dir=raw_cache
            ):
                if n_train >= target_train and n_val >= target_val:
                    break
                if split == "train" and n_train >= target_train:
                    continue
                if split == "val" and n_val >= target_val:
                    continue

                toks = tokenizer.encode(txt)
                toks.append(eos)
                if split == "train":
                    need = target_train - (n_train + len(tr_buf))
                    if len(toks) >= need:
                        tr_buf.extend(toks[:need])
                        np.asarray(tr_buf, dtype=np_dtype).tofile(f_tr)
                        n_train += len(tr_buf)
                        tr_buf.clear()
                    else:
                        tr_buf.extend(toks)
                        if len(tr_buf) >= flush_every:
                            np.asarray(tr_buf, dtype=np_dtype).tofile(f_tr)
                            n_train += len(tr_buf)
                            tr_buf.clear()
                    n_train_docs += 1
                else:
                    need = target_val - (n_val + len(va_buf))
                    if len(toks) >= need:
                        va_buf.extend(toks[:need])
                        np.asarray(va_buf, dtype=np_dtype).tofile(f_va)
                        n_val += len(va_buf)
                        va_buf.clear()
                    else:
                        va_buf.extend(toks)
                        if len(va_buf) >= flush_every:
                            np.asarray(va_buf, dtype=np_dtype).tofile(f_va)
                            n_val += len(va_buf)
                            va_buf.clear()
                    n_val_docs += 1

                cur_tot = n_train + len(tr_buf) + n_val + len(va_buf)
                if cur_tot >= next_report:
                    dt = time.perf_counter() - t0
                    rate = cur_tot / max(dt, 1e-3)
                    pct = 100.0 * cur_tot / max_tokens
                    print(
                        f"  [Disjoint Stream] {cur_tot:>11,} / {max_tokens:,} tokens ({pct:5.1f}%) | "
                        f"train={n_train+len(tr_buf):,} val={n_val+len(va_buf):,} | {rate/1e6:.2f}M tok/s | {dt:.0f}s",
                        flush=True,
                    )
                    next_report += report_every

            if tr_buf:
                np.asarray(tr_buf, dtype=np_dtype).tofile(f_tr)
                n_train += len(tr_buf)
                tr_buf.clear()
            if va_buf:
                np.asarray(va_buf, dtype=np_dtype).tofile(f_va)
                n_val += len(va_buf)
                va_buf.clear()

        if n_val == 0:
            train_tmp.unlink(missing_ok=True)
            val_tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Prepared 0 validation tokens for dataset='{dataset_name}'; aborting without empty shards.")
        train_tmp.replace(train_bin)
        val_tmp.replace(val_bin)

    train_sha = _sha256_file(train_bin)
    val_sha = _sha256_file(val_bin)
    meta = {
        "dataset": dataset_name,
        "tokenizer": tokenizer.name,
        "byte_level": tokenizer.byte_level,
        "hf_tokenizer": tokenizer.hf_tokenizer,
        "vocab_size": tokenizer.vocab_size,
        "eos_id": int(eos),
        "dtype": dtype_str,
        "disjoint_split": True,
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "train_docs": int(n_train_docs),
        "val_docs": int(n_val_docs),
        "train_sha256": train_sha,
        "val_sha256": val_sha,
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


class LMEvalStats:
    """Token-weighted cross entropy for unpadded, internally shifted LM windows."""

    def __init__(self) -> None:
        self.batches = self.windows = self.targets = 0
        self.nll = 0.0

    def add(self, mean_ce: float, labels: torch.Tensor) -> None:
        if not math.isfinite(mean_ce):
            raise ValueError("Non-finite validation loss")
        n = labels.size(0) * (labels.size(1) - 1)
        self.batches += 1
        self.windows += labels.size(0)
        self.targets += n
        self.nll += mean_ce * n

    def perplexity(self) -> float:
        return round(math.exp(min(self.nll / self.targets, 20.0)), 3)

    def counts(self) -> dict[str, int]:
        return {"batches": self.batches, "windows": self.windows, "targets": self.targets}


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
        if seq_len < 2 or self.stride < 1:
            raise ValueError("LM windows need seq_len >= 2 and a positive stride")
        # The loss shifts labels inside the window. The last complete window
        # requires no extra token and must not wrap around to the beginning.
        self.n_samples = max(0, 1 + (self.n_tokens - seq_len) // self.stride)
        self._mm: np.memmap | None = None

    def _get_mm(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        return self._mm

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.n_samples:
            raise IndexError(idx)
        mm = self._get_mm()
        start = idx * self.stride
        chunk = np.asarray(mm[start : start + self.seq_len], dtype=np.int64)
        ids = torch.from_numpy(chunk)
        return ids, ids.clone()
