from __future__ import annotations

import math
from typing import Protocol

import httpx
import numpy as np

from standardrag.config import Settings
from standardrag.ids import text_hash


class EmbeddingClient(Protocol):
    dim: int
    model: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_text(self, text: str) -> list[float]:
        ...


class OpenAICompatibleEmbeddingClient:
    def __init__(self, settings: Settings):
        if settings.embedding_binding != "openai":
            raise ValueError(f"unsupported embedding binding for MVP: {settings.embedding_binding}")
        if not settings.embedding_api_key:
            raise ValueError("EMBEDDING_BINDING_API_KEY is required for vector indexing")
        self.dim = settings.embedding_dim
        self.model = settings.embedding_model
        self.host = settings.embedding_host.rstrip("/")
        self.api_key = settings.embedding_api_key
        self.timeout = settings.embedding_timeout
        self.batch_size = settings.embedding_batch_num
        self.send_dim = settings.embedding_send_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.batch_size < 1:
            raise ValueError(f"embedding batch size must be positive: {self.batch_size}")
        embeddings: list[list[float]] = []
        for batch in _batches(texts, self.batch_size):
            payload = self._post_embeddings(batch)
            embeddings.extend(item["embedding"] for item in sorted(payload["data"], key=lambda item: item["index"]))
        for embedding in embeddings:
            if len(embedding) != self.dim:
                raise ValueError(f"embedding dimension mismatch: expected {self.dim}, got {len(embedding)}")
        return embeddings

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _post_embeddings(self, texts: list[str]) -> dict:
        body: dict = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        if self.send_dim:
            body["dimensions"] = self.dim
        response = httpx.post(
            f"{self.host}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body,
            timeout=self.timeout,
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise RuntimeError(f"embedding request failed: {error.response.text}") from error
        return response.json()


class HashEmbeddingClient:
    def __init__(self, dim: int = 64, model: str = "hash-embedding"):
        self.dim = dim
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]

    def embed_text(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokens(text)
        if not tokens:
            tokens = [text_hash(text)]
        for token in tokens:
            digest = text_hash(token)
            index = int(digest[:8], 16) % self.dim
            sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(float(np.dot(vector, vector)))
        if norm == 0:
            return vector.tolist()
        return (vector / norm).tolist()


def _tokens(text: str) -> list[str]:
    lowered = text.lower()
    ascii_tokens = [token for token in lowered.replace("_", " ").split() if token]
    cjk_tokens = [char for char in lowered if "\u4e00" <= char <= "\u9fff"]
    return ascii_tokens + cjk_tokens


def _batches(values: list[str], batch_size: int) -> list[list[str]]:
    return [values[index : index + batch_size] for index in range(0, len(values), batch_size)]
