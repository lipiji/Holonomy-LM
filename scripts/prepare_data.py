"""Prepare cached uint16 memmap binary shards once so ALL models train on bit-identical corpora.

Example (GPU Server with HuggingFace mirror if in China):
    HF_ENDPOINT=https://hf-mirror.com python scripts/prepare_data.py \
        --dataset general_code_mix --max-tokens 200000000 --out-dir data_cache/general_code_mix
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pretrain_data import prepare_pretrain_shards
from data.tokenizer import HolonomyTokenizer


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare cached uint16 pretraining shards")
    p.add_argument(
        "--dataset",
        type=str,
        default="fineweb_edu",
        choices=["fineweb_edu", "wikitext103", "wikitext103_val", "tinystories", "python_code", "general_code_mix", "local", "synthetic"],
    )
    p.add_argument("--data-path", type=str, default=None, help="Path to local text file if --dataset local")
    p.add_argument("--max-tokens", type=int, default=100_000_000)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--hf-tokenizer", type=str, default=None, help="Optional HF BPE tokenizer (e.g. gpt2, Qwen/Qwen2.5-0.5B, or local dir)")
    p.add_argument("--byte-level", action="store_true", help="Explicit offline UTF-8 byte mode (CPU smoke tests only)")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    tok = HolonomyTokenizer(byte_level=args.byte_level, hf_tokenizer=args.hf_tokenizer)
    out_dir = args.out_dir or str(ROOT / "data_cache" / f"{args.dataset}_{tok.name}")
    print(f"Preparing dataset='{args.dataset}' | tokenizer={tok.name} (vocab={tok.vocab_size}) -> {out_dir}")
    out = prepare_pretrain_shards(
        dataset_name=args.dataset,
        out_dir=out_dir,
        tokenizer=tok,
        max_tokens=args.max_tokens,
        val_ratio=args.val_ratio,
        local_path=args.data_path,
    )
    print(f"Done! Metadata saved at {out / 'meta.json'}", flush=True)
    # Bypass known PyArrow/aiohttp background-thread GIL crash on interpreter teardown after HF streaming break
    os._exit(0)


if __name__ == "__main__":
    main()
