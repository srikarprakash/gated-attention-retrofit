"""Training stream (FineWeb-Edu) and evaluation text (WikiText-2)."""
from __future__ import annotations

import torch


def fineweb_token_stream(tokenizer, seed: int = 0, docs_per_call: int = 64):
    """Endless stream of token-id lists, one per document, EOS appended."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    eos = tokenizer.eos_token_id
    texts = []
    for ex in ds:
        texts.append(ex["text"])
        if len(texts) == docs_per_call:
            for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]:
                yield ids + [eos]
            texts = []


def packed_batches(stream, seq_len: int, batch_size: int):
    """Pack documents back-to-back into [batch_size, seq_len] blocks."""
    need = seq_len * batch_size
    buf: list[int] = []
    for ids in stream:
        buf.extend(ids)
        while len(buf) >= need:
            block, buf = buf[:need], buf[need:]
            yield torch.tensor(block, dtype=torch.long).view(batch_size, seq_len)


def synthetic_batches(vocab_size: int, seq_len: int, batch_size: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    while True:
        yield torch.randint(0, vocab_size, (batch_size, seq_len), generator=g)


def wikitext_ids(tokenizer, split: str = "test") -> torch.Tensor:
    """WikiText-2 (raw) split as one long token sequence."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    return torch.tensor(tokenizer(text, add_special_tokens=False)["input_ids"], dtype=torch.long)


def synthetic_ids(vocab_size: int, n_tokens: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (n_tokens,), generator=g)
