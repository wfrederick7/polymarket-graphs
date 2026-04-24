from __future__ import annotations

import json
import math
import urllib.request

from .http import ssl_context


class CohereEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str = "embed-v4.0",
        base_url: str = "https://api.cohere.com",
        batch_size: int = 96,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body = {
            "model": self.model,
            "input_type": "search_document",
            "embedding_types": ["float"],
            "inputs": [{"content": [{"type": "text", "text": text}]} for text in texts],
        }
        request = urllib.request.Request(
            f"{self.base_url}/v2/embed",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60, context=ssl_context()) as response:
            payload = json.loads(response.read().decode("utf-8"))
        embeddings = payload.get("embeddings", {}).get("float", [])
        if len(embeddings) != len(texts):
            raise ValueError(f"Cohere returned {len(embeddings)} embeddings for {len(texts)} texts")
        return [normalize([float(value) for value in vector]) for vector in embeddings]


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))

