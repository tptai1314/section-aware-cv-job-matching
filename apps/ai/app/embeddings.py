"""Embedding văn bản bằng BGE-M3 (lazy singleton)."""

from __future__ import annotations

import threading

from . import errors

_lock = threading.Lock()
_embedder = None


class Embedder:
    def __init__(self, model_id: str, device: str):
        import os
        from sentence_transformers import SentenceTransformer

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        resolved_path = model_id
        try:
            from huggingface_hub import snapshot_download

            # Resolve local cached snapshot directory first so transformers>=4.57
            # treats it as `_is_local=True` and never hits HuggingFace API with
            # a stale/expired OAuth token during tokenizer init.
            try:
                resolved_path = snapshot_download(model_id, local_files_only=True)
            except Exception:
                resolved_path = snapshot_download(model_id, token=False)
        except Exception:
            resolved_path = model_id

        self.model = SentenceTransformer(
            resolved_path,
            device=device,
            trust_remote_code=True,
            local_files_only=os.path.isdir(resolved_path),
        )
        self.model.max_seq_length = 512
        self.model_id = model_id
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]


def get_embedder(model_id: str | None = None, device: str = "cpu") -> Embedder:
    global _embedder
    with _lock:
        if _embedder is None or (model_id and _embedder.model_id != model_id):
            _embedder = Embedder(model_id or "BAAI/bge-m3", device)
        return _embedder


def embed(texts: list[str], model_id: str | None = None, device: str = "cpu") -> list[list[float]]:
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise errors.cv_file_invalid()
    return get_embedder(model_id, device).encode(texts)


def embed_texts(texts: list[str], settings) -> list[list[float]]:
    cleaned = [str(t or "").strip() or "empty" for t in texts]
    return embed(cleaned, settings.embed_model, settings.embed_device)