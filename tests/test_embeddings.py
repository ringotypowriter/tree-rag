from __future__ import annotations

import httpx

from standardrag.config import load_settings
from standardrag.embeddings import OpenAICompatibleEmbeddingClient


class _EmbeddingResponse:
    def __init__(self, count: int, dim: int):
        self.count = count
        self.dim = dim

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {
            "data": [
                {"index": index, "embedding": [float(index)] * self.dim}
                for index in range(self.count)
            ]
        }


def test_openai_compatible_embedding_batches_dashscope_requests(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "EMBEDDING_BINDING=openai",
                "EMBEDDING_BINDING_HOST=https://dashscope.aliyuncs.com/compatible-mode/v1",
                "EMBEDDING_BINDING_API_KEY=test-key",
                "EMBEDDING_MODEL=text-embedding-v3",
                "EMBEDDING_DIM=4",
                "EMBEDDING_BATCH_NUM=10",
                "EMBEDDING_SEND_DIM=true",
            ]
        ),
        encoding="utf-8",
    )
    requests: list[dict] = []

    def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _EmbeddingResponse:
        requests.append(json)
        return _EmbeddingResponse(len(json["input"]), dim=4)

    monkeypatch.setattr(httpx, "post", fake_post)

    client = OpenAICompatibleEmbeddingClient(load_settings(tmp_path))
    embeddings = client.embed_texts([f"text {index}" for index in range(11)])

    assert len(embeddings) == 11
    assert [len(request["input"]) for request in requests] == [10, 1]
    assert all(request["encoding_format"] == "float" for request in requests)
    assert all(request["dimensions"] == 4 for request in requests)
