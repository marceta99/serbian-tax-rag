import numpy as np
import pytest

from taxrag.store_numpy import search


def test_closest_first_with_cosine_scores():
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    hits = search(vectors, np.array([0.0, 1.0]), k=2)
    assert [row for row, _ in hits] == [2, 1]
    assert [score for _, score in hits] == pytest.approx([1.0, 0.8])


def test_k_larger_than_the_number_of_chunks():
    assert len(search(np.eye(3), np.array([1.0, 0.0, 0.0]), k=10)) == 3
