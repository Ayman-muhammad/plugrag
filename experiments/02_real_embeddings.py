
from plugrag.infrastructure.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)

from plugrag.infrastructure.embeddings.similarity import cosine_similarity


def main() -> None:
    embedder = SentenceTransformerEmbedder()

    sentences = [
        "How do I train a machine learning model?",
        "What are the steps for training an ML model?",
        "The weather is sunny in Nairobi.",
    ]

    embeddings = embedder.embed(sentences)

    print("\nPLUGRAG - REAL TEXT EMBEDDING EXPERIMENT")
    print("=" * 55)

    for index, (sentence, vector) in enumerate(
        zip(sentences, embeddings),
        start=1,
    ):
        print(f"\nSentence {index}: {sentence}")
        print(f"Vector dimensions: {len(vector)}")
        print(f"First 10 values: {vector[:10]}")

    print("\nSEMANTIC SIMILARITY")
    print("=" * 55)

    similarity_ab = cosine_similarity(embeddings[0], embeddings[1])
    similarity_ac = cosine_similarity(embeddings[0], embeddings[2])

    print(f"Sentence A vs B: {similarity_ab:.4f}")
    print(f"Sentence A vs C: {similarity_ac:.4f}")


if __name__ == "__main__":
    main()
