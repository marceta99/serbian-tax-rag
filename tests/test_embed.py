import numpy as np

from taxrag.embed import chunk_vectors


class FakeEmbedder:
    def __init__(self, name="fake"):
        self.name = name
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.array([[len(text), 1.0] for text in texts])


def test_vectors_are_computed_again_only_after_a_change(tmp_path):
    path = tmp_path / "vectors.npz"
    embedder = FakeEmbedder()
    first = chunk_vectors(embedder, ["a", "bb"], path)
    assert np.array_equal(chunk_vectors(embedder, ["a", "bb"], path), first)
    assert embedder.calls == 1

    assert chunk_vectors(embedder, ["a", "bbb"], path)[1][0] == 3  # a text changed
    assert embedder.calls == 2

    other = FakeEmbedder("other model")
    chunk_vectors(other, ["a", "bbb"], path)
    assert other.calls == 1
