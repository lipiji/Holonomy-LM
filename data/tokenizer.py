"""Unified GPT-2 BPE (tiktoken) + ChatML Special Tokens Tokenizer with Offline Byte Fallback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpecialTokens:
    pad_id: int
    bos_id: int
    eos_id: int
    user_id: int
    asst_id: int
    turn_end_id: int


class HolonomyTokenizer:
    """Tokenizer wrapping tiktoken GPT-2 BPE (vocab padded to 50304) or UTF-8 bytes (vocab 320)."""

    def __init__(self, byte_level: bool = False) -> None:
        self.byte_level = byte_level
        self._enc = None

        if not byte_level:
            try:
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
                # Pad vocab to multiple of 64 for optimal Tensor Core matmul
                self.vocab_size = 50304
                return
            except ImportError:
                self.byte_level = True

        # Zero-dependency UTF-8 byte fallback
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

    def encode(self, text: str) -> list[int]:
        if self._enc is not None:
            return self._enc.encode_ordinary(text)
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
            clean = [i for i in ids if i < self._enc.n_vocab] if skip_special else [i for i in ids if i < self._enc.n_vocab]
            return self._enc.decode(clean)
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
