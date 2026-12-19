
import math


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two vectors."""

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a ** 2 for a in vector_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero vectors are not supported.")

    return dot_product / (magnitude_a * magnitude_b)


infrastructure = [1, 2, 3]
similar_infrastructure = [2, 4, 6]
unrelated = [-1, 2, -1]

print(
    "Similar vectors:",
    cosine_similarity(infrastructure, similar_infrastructure)
)

print(
    "Different vectors:",
    cosine_similarity(infrastructure, unrelated)
)
