import pytest

from plugrag.infrastructure.embeddings.similarity import cosine_similarity


def test_identical_vectors_have_similarity_one():
    vector = [1, 2, 3]

    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero():
    vector_a = [1, 0]
    vector_b = [0, 1]

    assert cosine_similarity(vector_a, vector_b) == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_negative_one():
    vector_a = [1, 0]
    vector_b = [-1, 0]

    assert cosine_similarity(vector_a, vector_b) == pytest.approx(-1.0)


def test_zero_vector_raises_value_error():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])


def test_different_dimensions_raise_value_error():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])