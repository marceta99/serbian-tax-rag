"""Turn texts into vectors: texts with a similar meaning get vectors that point the same way.

uv run python -m taxrag.embed computes the vectors of all chunks (about 15 minutes on CPU).
"""

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from taxrag.chunk import CHUNKS

VECTORS = Path("data/processed/embeddings.npz")


class Embedder(Protocol):
    """Anything with these two can replace bge-m3 (M14 compares it with API models)."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """One row per text, each of length 1, so a dot product of two rows is their cosine."""
        ...


class BgeM3Embedder:
    name = "BAAI/bge-m3"

    def __init__(self) -> None:
        from FlagEmbedding import BGEM3FlagModel  # slow import, only needed here

        self.model = BGEM3FlagModel(self.name, use_fp16=False, devices="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:
        # max_length is in tokens and cuts off the rest; the longest chunk must fit
        return self.model.encode(texts, batch_size=8, max_length=2048)["dense_vecs"]


def load_chunks() -> list[dict]:
    with CHUNKS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chunk_vectors(embedder: Embedder, texts: list[str], path: Path = VECTORS) -> np.ndarray:
    """Vectors of all chunks, row i for texts[i]. Computed again only if a text or the model changed."""
    key = hashlib.sha256(json.dumps([embedder.name, *texts]).encode()).hexdigest()
    if path.exists():
        with np.load(path) as saved:
            if saved["key"] == key:
                return saved["vectors"]
    vectors = embedder.embed(texts)
    np.savez(path, key=key, vectors=vectors)
    return vectors


def main() -> None:
    vectors = chunk_vectors(BgeM3Embedder(), [chunk["text"] for chunk in load_chunks()])
    print(f"{vectors.shape[0]} chunks, {vectors.shape[1]} numbers each")


if __name__ == "__main__":
    main()
