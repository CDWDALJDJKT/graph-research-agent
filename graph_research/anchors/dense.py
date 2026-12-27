"""Offline retrieval backends. Instantiate only in the precomputation process.

BGE-M3 uses its dense CLS vector only. Qwen formatting and pooling follow the
model cards for Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B (Apache-2.0).
"""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer


_TASK = "Given a web search query, retrieve relevant passages that answer the query"
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class _Backend:
    def __init__(self, model_path, device, batch_size, max_length, *, rerank):
        path = Path(model_path).resolve(strict=True)
        if batch_size < 1 or not 2 <= max_length <= 8192:
            raise ValueError("Expected batch_size >= 1 and max_length in [2, 8192]")
        self.batch_size = batch_size
        self.max_length = max_length
        self.last_lengths = []
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        self.qwen = config.model_type == "qwen3"
        if not self.qwen and (rerank or config.model_type != "xlm-roberta"):
            raise ValueError(f"Unsupported model at {path} for rerank={rerank}")
        config.use_cache = False
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="left" if self.qwen else "right"
        )
        loader = AutoModelForCausalLM if rerank else AutoModel
        flash = self.qwen and self.device.type == "cuda" and find_spec("flash_attn") is not None
        self.model = loader.from_pretrained(
            path, config=config, local_files_only=True, weights_only=True,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            attn_implementation="flash_attention_2" if flash else "sdpa",
        ).to(self.device).eval()

    def _batches(self, rows):
        # Group similar lengths, cap the padded tokens, then scatter to input order.
        self.last_lengths = list(map(len, rows))
        order = sorted(range(len(rows)), key=self.last_lengths.__getitem__, reverse=True)
        start = 0
        while start < len(order):
            width = len(rows[order[start]])
            size = min(self.batch_size, max(1, 16384 // width))
            ids = order[start:start + size]
            batch = self.tokenizer.pad(
                {"input_ids": [rows[i] for i in ids]}, padding=True,
                return_attention_mask=True, return_tensors="pt",
            )
            yield ids, batch.to(self.device)
            start += size


class Dense(_Backend):
    """Return normalized float32 vectors. Pass query=True for Qwen queries."""

    def __init__(self, model_path, device="cpu", *, batch_size=32, max_length=8192):
        super().__init__(model_path, device, batch_size, max_length, rerank=False)

    @torch.inference_mode()
    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        result = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        if not texts:
            self.last_lengths = []
            return result
        if self.qwen and query:
            texts = [f"Instruct: {_TASK}\nQuery:{text}" for text in texts]
        rows = self.tokenizer(
            texts, truncation=True, max_length=self.max_length, return_attention_mask=False,
        )["input_ids"]
        if self.qwen:
            # The Qwen tokenizer can produce no tokens for an empty passage.
            rows = [row or [self.tokenizer.eos_token_id] for row in rows]
        for ids, batch in self._batches(rows):
            states = self.model(**batch).last_hidden_state
            pooled = states[:, -1] if self.qwen else states[:, 0]
            result[ids] = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()
        return result


class Ranker(_Backend):
    """Qwen3 reranker. Return P(yes | yes or no) for each input passage."""

    def __init__(self, model_path, device="cpu", *, batch_size=16, max_length=8192):
        super().__init__(model_path, device, batch_size, max_length, rerank=True)
        self.prefix = self.tokenizer.encode(_PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(_SUFFIX, add_special_tokens=False)
        self.body_limit = self.max_length - len(self.prefix) - len(self.suffix)
        if self.body_limit < 1:
            raise ValueError("max_length leaves no space for the reranker input")
        self.labels = self.tokenizer.convert_tokens_to_ids(["no", "yes"])

    def rank(self, question: str, texts: list[str]) -> np.ndarray:
        return self.rank_pairs([question] * len(texts), texts)

    @torch.inference_mode()
    def rank_pairs(self, questions: list[str], texts: list[str]) -> np.ndarray:
        """Batch aligned query-document pairs. Never build a cross-question score matrix."""
        if len(questions) != len(texts):
            raise ValueError("Queries and passages must have the same length")
        result = np.empty(len(texts), dtype=np.float32)
        if not texts:
            self.last_lengths = []
            return result
        bodies = self.tokenizer(
            [f"<Instruct>: {_TASK}\n<Query>: {q}\n<Document>: {doc}" for q, doc in zip(questions, texts)],
            truncation=True, max_length=self.body_limit,
            add_special_tokens=False, return_attention_mask=False,
        )["input_ids"]
        rows = [self.prefix + body + self.suffix for body in bodies]
        for ids, batch in self._batches(rows):
            # Keep only the answer position rather than all sequence x vocabulary logits.
            logits = self.model(**batch, logits_to_keep=1).logits[:, -1, self.labels]
            result[ids] = logits.float().softmax(dim=-1)[:, 1].cpu().numpy()
        return result
