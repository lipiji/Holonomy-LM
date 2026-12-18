"""Standard BPE Tokenizer for Holonomy-LM (tiktoken GPT-2 / HF AutoTokenizer BPE + explicit byte mode).

NEVER silently downgrades to byte-level when BPE is requested!
Supports:
  1. Default BPE ("auto"): tries tiktoken GPT-2 BPE first, falls back to HuggingFace AutoTokenizer("gpt2")
     (which respects HF_ENDPOINT=https://hf-mirror.com on servers in China!).
  2. Any HuggingFace BPE tokenizer via `hf_tokenizer` (e.g. "gpt2", "Qwen/Qwen2.5-0.5B", local dir).
  3. Explicit offline byte-level fallback ONLY when `byte_level=True` is passed.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass
class SpecialTokens:
    pad_id: int
    bos_id: int
    eos_id: int
    user_id: int
    asst_id: int
    turn_end_id: int


def _pad_to_64(n: int) -> int:
    return ((n + 63) // 64) * 64


class HolonomyTokenizer:
    """Unified BPE tokenizer (tiktoken / HuggingFace AutoTokenizer) with explicit byte-level option."""

    def __init__(self, byte_level: bool = False, hf_tokenizer: str | None = None) -> None:
        self.byte_level = byte_level
        self.hf_tokenizer = hf_tokenizer
        self._enc = None
        self._hf = None

        if byte_level:
            base_n = 256
            self.name = "utf8-bytes"
            self.special = SpecialTokens(
                pad_id=base_n + 0,
                bos_id=base_n + 1,
                eos_id=base_n + 2,
                user_id=base_n + 3,
                asst_id=base_n + 4,
                turn_end_id=base_n + 5,
            )
            self.vocab_size = 320
            return

        # 1. Explicit HuggingFace BPE tokenizer (e.g. "gpt2", "Qwen/Qwen2.5-0.5B", or local path)
        if hf_tokenizer:
            self._init_hf(hf_tokenizer)
            return

        # 2. Default BPE: try tiktoken GPT-2 first (using bundled offline assets/tiktoken_cache if present!)
        tiktoken_err = None
        try:
            bundled_cache = Path(__file__).resolve().parent.parent / "assets" / "tiktoken_cache"
            if bundled_cache.is_dir() and any(bundled_cache.iterdir()):
                os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(bundled_cache))
            import tiktoken
            self._enc = tiktoken.get_encoding("gpt2")
            base_n = self._enc.n_vocab  # 50257
            self.name = "tiktoken-gpt2"
            self.special = SpecialTokens(
                pad_id=base_n + 0,
                bos_id=base_n + 1,
                eos_id=base_n + 2,
                user_id=base_n + 3,
                asst_id=base_n + 4,
                turn_end_id=base_n + 5,
            )
            self.vocab_size = _pad_to_64(base_n + 6)  # 50304
            return
        except Exception as err:
            tiktoken_err = err

        hf_err = None
        try:
            self._init_hf("gpt2")
            return
        except Exception as err:
            hf_err = err

        raise RuntimeError(
            "Failed to initialize a standard BPE tokenizer (refusing to silently fall back to utf8-bytes!).\n"
            f"  - tiktoken error: {tiktoken_err}\n"
            f"  - HF AutoTokenizer('gpt2') error: {hf_err}\n"
            "Fix: run `pip install tiktoken transformers` (or set `export HF_ENDPOINT=https://hf-mirror.com` "
            "or pass `--hf-tokenizer <local_bpe_dir>`). Only pass `--byte-level` for offline CPU smoke tests."
        )

    def _init_hf(self, repo_or_path: str) -> None:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(repo_or_path, use_fast=True)
        self._hf = hf
        base_n = int(len(hf))
        safe_name = repo_or_path.replace("/", "_").replace("\\", "_").strip("_")
        self.name = f"hf-{safe_name}"
        self.hf_tokenizer = repo_or_path
        # Append 6 clean ChatML/control special IDs beyond base tokenizer range
        self.special = SpecialTokens(
            pad_id=base_n + 0,
            bos_id=base_n + 1,
            eos_id=base_n + 2,
            user_id=base_n + 3,
            asst_id=base_n + 4,
            turn_end_id=base_n + 5,
        )
        self.vocab_size = _pad_to_64(base_n + 6)

    @classmethod
    def from_meta(cls, meta: dict) -> "HolonomyTokenizer":
        return cls(
            byte_level=bool(meta.get("byte_level", False)),
            hf_tokenizer=meta.get("hf_tokenizer", None),
        )

    def to_meta(self) -> dict:
        return {
            "name": self.name,
            "byte_level": self.byte_level,
            "hf_tokenizer": self.hf_tokenizer,
            "vocab_size": self.vocab_size,
        }

    def encode(self, text: str) -> list[int]:
        if self._enc is not None:
            return self._enc.encode_ordinary(text)
        if self._hf is not None:
            return self._hf.encode(text, add_special_tokens=False)
        return list(text.encode("utf-8", errors="ignore"))

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        sp_set = {
            self.special.pad_id,
            self.special.bos_id,
            self.special.eos_id,
            self.special.user_id,
            self.special.asst_id,
            self.special.turn_end_id,
        }
        if self._enc is not None:
            clean = [i for i in ids if 0 <= i < self._enc.n_vocab]
            return self._enc.decode(clean)
        if self._hf is not None:
            base_n = len(self._hf)
            clean = [i for i in ids if 0 <= i < base_n]
            return self._hf.decode(clean, skip_special_tokens=skip_special)
        clean_bytes = bytes(i for i in ids if 0 <= i < 256 and (not skip_special or i not in sp_set))
        return clean_bytes.decode("utf-8", errors="replace")

    def format_sft_prompt(self, instruction: str, input_text: str = "") -> list[int]:
        prompt_str = instruction.strip()
        if input_text and input_text.strip():
            prompt_str = f"{prompt_str}\n\nInput:\n{input_text.strip()}"
        return [self.special.bos_id, self.special.user_id] + self.encode(prompt_str) + [
            self.special.turn_end_id,
            self.special.asst_id,
        ]

    def format_sft_example(
        self,
        instruction: str,
        response: str,
        input_text: str = "",
        max_seq_len: int = 1024,
    ) -> tuple[list[int], list[int]]:
        """Return (input_ids, labels) with exact prompt-token loss masking (labels = -100 on prompt)."""
        prompt_ids = self.format_sft_prompt(instruction, input_text)
        resp_ids = self.encode(response.strip()) + [self.special.turn_end_id, self.special.eos_id]

        full_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids

        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
            labels = labels[:max_seq_len]

        return full_ids, labels
