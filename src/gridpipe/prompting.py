"""Tokenizer loading and prompt formatting for MOSS-Image."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

Tokenizer = Any


def load_tokenizer(tokenizer_dir: str | Path) -> Tokenizer:
    """Load a local HF tokenizer without network access."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)


def tokenize_prompt(
    tokenizer: Tokenizer, text: str, max_sequence_length: int = 4096
) -> dict[str, Any]:
    """Apply the MOSS chat template and return token IDs, mask, and length."""
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=max_sequence_length
    )
    ids = inputs["input_ids"][0].to(torch.int64)
    mask = inputs["attention_mask"][0].to(torch.bool)
    return {"input_ids": ids, "attention_mask": mask, "text_length": int(ids.shape[0])}
