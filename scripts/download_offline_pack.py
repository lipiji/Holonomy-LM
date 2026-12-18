"""Download real SFT (GSM8K, Alpaca-Cleaned, Code-Alpaca) and Base (WikiText-103) datasets
directly via huggingface_hub + pyarrow/pandas into `data_cache/` for 100% offline GPU server runs!

Run locally on a machine with good internet, then SFTP `data_cache/` to `<server>/Holonomy-LM/data_cache/`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def download_sft_pack(out_root: Path, seed: int = 42) -> dict:
    sft_dir = out_root / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats = {}

    # 1. GSM8K (train + test)
    print(">>> [1/3] Downloading openai/gsm8k ...")
    gsm_tr_pq = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    gsm_te_pq = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    df_tr, df_te = pd.read_parquet(gsm_tr_pq), pd.read_parquet(gsm_te_pq)
    gsm_tr = [{"instruction": f"Solve step by step:\n{r.question}", "input": "", "output": r.answer} for r in df_tr.itertuples()]
    gsm_te = [{"instruction": f"Solve step by step:\n{r.question}", "input": "", "output": r.answer} for r in df_te.itertuples()]
    _write_jsonl(sft_dir / "gsm8k_train.jsonl", gsm_tr)
    _write_jsonl(sft_dir / "gsm8k_test.jsonl", gsm_te)
    stats["gsm8k"] = {"train": len(gsm_tr), "test": len(gsm_te)}
    print(f"    Saved gsm8k: train={len(gsm_tr)}, test={len(gsm_te)}")

    # 2. Alpaca-Cleaned
    print(">>> [2/3] Downloading yahma/alpaca-cleaned ...")
    alp_json = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset")
    raw_alp = json.loads(Path(alp_json).read_text(encoding="utf-8"))
    alp_recs = [{"instruction": r["instruction"], "input": r.get("input", ""), "output": r["output"]} for r in raw_alp]
    rng.shuffle(alp_recs)
    _write_jsonl(sft_dir / "alpaca_cleaned.jsonl", alp_recs)
    stats["alpaca_cleaned"] = len(alp_recs)
    print(f"    Saved alpaca_cleaned: {len(alp_recs)}")

    # 3. Python Code Instructions 18K
    print(">>> [3/3] Downloading iamtarun/python_code_instructions_18k_alpaca ...")
    files = list_repo_files("iamtarun/python_code_instructions_18k_alpaca", repo_type="dataset")
    pq_files = [f for f in files if f.endswith(".parquet")]
    code_recs = []
    for pf in pq_files:
        p = hf_hub_download("iamtarun/python_code_instructions_18k_alpaca", pf, repo_type="dataset")
        dfc = pd.read_parquet(p)
        for row in dfc.itertuples():
            code_recs.append({
                "instruction": str(getattr(row, "instruction", "")),
                "input": str(getattr(row, "input", "")),
                "output": str(getattr(row, "output", "")),
            })
    rng.shuffle(code_recs)
    _write_jsonl(sft_dir / "code_alpaca.jsonl", code_recs)
    stats["code_alpaca"] = len(code_recs)
    print(f"    Saved code_alpaca: {len(code_recs)}")

    # 4. Build unified balanced sft_mix (train + val)
    alp_tr, alp_va = alp_recs[:-400], alp_recs[-400:]
    code_tr, code_va = code_recs[:-400], code_recs[-400:]
    mix_tr = alp_tr[:12000] + gsm_tr + code_tr[:12000]
    mix_va = alp_va[:200] + gsm_te[:200] + code_va[:200]
    rng.shuffle(mix_tr)
    _write_jsonl(sft_dir / "sft_mix_train.jsonl", mix_tr)
    _write_jsonl(sft_dir / "sft_mix_val.jsonl", mix_va)
    stats["sft_mix"] = {"train": len(mix_tr), "val": len(mix_va)}
    print(f"    Saved sft_mix: train={len(mix_tr)}, val={len(mix_va)}")
    return stats


def download_wikitext103_bpe(out_root: Path, tok: HolonomyTokenizer) -> dict:
    """Download WikiText-103-raw-v1 parquets and pack into uint16 BPE train.bin + val.bin."""
    out = out_root / "wikitext103_bpe"
    out.mkdir(parents=True, exist_ok=True)
    print(">>> Downloading Salesforce/wikitext (wikitext-103-raw-v1) ...")
    files = list_repo_files("Salesforce/wikitext", repo_type="dataset")
    tr_pqs = sorted(f for f in files if f.startswith("wikitext-103-raw-v1/train-") and f.endswith(".parquet"))
    va_pqs = sorted(f for f in files if f.startswith("wikitext-103-raw-v1/validation-") and f.endswith(".parquet"))

    eos = tok.special.eos_id

    def encode_pqs(pqs: list[str]) -> np.ndarray:
        buf: list[int] = []
        for pf in pqs:
            lp = hf_hub_download("Salesforce/wikitext", pf, repo_type="dataset")
            df = pd.read_parquet(lp)
            for txt in df["text"]:
                if isinstance(txt, str) and txt.strip():
                    buf.extend(tok.encode(txt))
                    buf.append(eos)
        np_dt = np.uint16 if tok.vocab_size <= 65535 else np.uint32
        return np.array(buf, dtype=np_dt)

    tr_arr = encode_pqs(tr_pqs)
    va_arr = encode_pqs(va_pqs)
    tr_arr.tofile(out / "train.bin")
    va_arr.tofile(out / "val.bin")

    dtype_str = "uint16" if tok.vocab_size <= 65535 else "uint32"
    meta = {
        "dataset": "wikitext103",
        "tokenizer": tok.name,
        "byte_level": tok.byte_level,
        "hf_tokenizer": tok.hf_tokenizer,
        "vocab_size": tok.vocab_size,
        "dtype": dtype_str,
        "train_tokens": int(len(tr_arr)),
        "val_tokens": int(len(va_arr)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"    Saved wikitext103_bpe: train={len(tr_arr):,} toks, val={len(va_arr):,} toks")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Download real SFT and Base datasets locally for SFTP offline transfer")
    p.add_argument("--sft", action="store_true", help="Download GSM8K + Alpaca-Cleaned + Code-Alpaca + sft_mix")
    p.add_argument("--wikitext103", action="store_true", help="Download & tokenize WikiText-103 BPE (~230MB)")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "data_cache"))
    args = p.parse_args()

    out_root = Path(args.out_dir)
    if args.sft:
        download_sft_pack(out_root)
    if args.wikitext103:
        tok = HolonomyTokenizer(byte_level=False)
        download_wikitext103_bpe(out_root, tok)


if __name__ == "__main__":
    main()
