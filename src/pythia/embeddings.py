"""Shared embedding generation using sentence-transformers."""

from __future__ import annotations

import threading

_model = None
_lock = threading.Lock()

MODEL_NAME = "all-MiniLM-L6-v2"
DIMENSIONS = 384

# One sentence is too little work to share out. With a thread per core, a question took 7 s on a
# busy 30-core machine and 21 ms with two.
_THREADS = 2


def quiet_loading() -> None:
    """Keep transformers' weight-loading progress bars out of command output."""
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()


def _get_model():
    """Lazy-load the sentence-transformers model (thread-safe)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(min(_THREADS, torch.get_num_threads()))
                quiet_loading()
                # A question takes milliseconds on the CPU. The GPU's memory belongs to the LLM.
                _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def warm_up() -> None:
    """Load the model ahead of the first question."""
    _get_model()


def generate_embedding_list(text: str) -> list[float]:
    """Generate embedding as a list of floats."""
    model = _get_model()
    return model.encode(text).tolist()


def generate_embedding(text: str) -> str:
    """Generate embedding as a JSON array string (for Oracle TO_VECTOR)."""
    values = generate_embedding_list(text)
    return "[" + ",".join(map(str, values)) + "]"


def similarities(text: str, others: list[str]) -> list[float]:
    """Cosine similarity of ``text`` to each of ``others``."""
    if not others:
        return []
    vectors = _get_model().encode([text, *others], normalize_embeddings=True)
    return (vectors[1:] @ vectors[0]).tolist()
