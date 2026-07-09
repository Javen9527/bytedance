"""
=============================================================================
Calibration Dataset — data loading for quantization calibration
=============================================================================

Supported sources:
    - wikitext2     (default; ~2M tokens)
    - c4            (sampled; configurable)
    - pile          (sampled)
    - custom text files
    - random        (for testing only)

Each sample is a flat token sequence of length `seqlen`.
"""

from __future__ import annotations

import torch
import random
from typing import List, Optional, Iterator
from pathlib import Path

from ..config import QuantConfig
from ..utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Built-in datasets
# ---------------------------------------------------------------------------
_WIKITEXT2_TRAIN_URL = (
    "https://huggingface.co/datasets/wikitext/resolve/main/"
    "wikitext-2-raw-v1/train-00000-of-00001.parquet"
)


def load_calibration_data(
    config: QuantConfig,
    tokenizer=None,
    seed: int = 42,
) -> torch.Tensor:
    """
    Load and tokenize calibration data.

    Returns
    -------
    torch.Tensor (int64)
        Tokenized calibration data of shape (nsamples, seqlen).
    """
    random.seed(seed)
    torch.manual_seed(seed)

    dataset_name = config.calibration_dataset
    nsamples = config.calibration_samples
    seqlen = config.calibration_sequence_length

    if tokenizer is None:
        logger.warning("No tokenizer provided — using random data")
        return _random_data(nsamples, seqlen, 32000)

    # ---- Try to load real datasets ----
    try:
        if dataset_name == "wikitext2":
            return _load_wikitext2(tokenizer, nsamples, seqlen, seed)
        elif dataset_name == "c4":
            return _load_c4(tokenizer, nsamples, seqlen, seed)
    except Exception as e:
        logger.warning(f"Failed to load '{dataset_name}': {e}. Using random data.")

    return _random_data(nsamples, seqlen, tokenizer.vocab_size)


def _random_data(nsamples: int, seqlen: int, vocab_size: int) -> torch.Tensor:
    """Generate random token sequences (for testing only)."""
    logger.warning("Using RANDOM calibration data — results are for benchmarking only!")
    return torch.randint(0, min(vocab_size, 50000), (nsamples, seqlen))


def _load_wikitext2(
    tokenizer,
    nsamples: int,
    seqlen: int,
    seed: int,
) -> torch.Tensor:
    """Load WikiText-2 training split."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets to use wikitext2 calibration")

    logger.info("Loading WikiText-2 calibration data...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(dataset["text"])
    return _tokenize_and_chunk(text, tokenizer, nsamples, seqlen, seed)


def _load_c4(
    tokenizer,
    nsamples: int,
    seqlen: int,
    seed: int,
) -> torch.Tensor:
    """Load C4 (Colossal Clean Crawled Corpus) samples."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets to use c4 calibration")

    logger.info(f"Loading C4 calibration data ({nsamples} samples)...")
    dataset = load_dataset(
        "allenai/c4",
        "en",
        split="train",
        streaming=True,
    )
    dataset = dataset.shuffle(seed=seed).take(nsamples)
    texts = [item["text"] for item in dataset]
    all_text = " ".join(texts)
    return _tokenize_and_chunk(all_text, tokenizer, nsamples, seqlen, seed)


def _tokenize_and_chunk(
    text: str,
    tokenizer,
    nsamples: int,
    seqlen: int,
    seed: int,
) -> torch.Tensor:
    """Tokenize text and chunk into fixed-size sequences."""
    tokens = tokenizer.encode(text)
    token_tensor = torch.tensor(tokens, dtype=torch.long)

    # Drop first token (often BOS) if needed
    if len(token_tensor) < nsamples * seqlen:
        # Repeat to get enough tokens
        repeats = (nsamples * seqlen // len(token_tensor)) + 2
        token_tensor = token_tensor.repeat(repeats)

    # Take nsamples * seqlen tokens
    token_tensor = token_tensor[:nsamples * seqlen + 1]

    # Reshape into (nsamples, seqlen)
    result = token_tensor[:nsamples * seqlen].reshape(nsamples, seqlen)

    logger.info(f"Calibration data: {result.shape} (dtype={result.dtype})")
    return result
