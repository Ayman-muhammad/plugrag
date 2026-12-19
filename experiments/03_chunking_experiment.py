from plugrag.application.chunking import CharacterChunker
from plugrag.domain.models import Document


def main() -> None:
    content = """
    Retrieval-Augmented Generation (RAG) combines information retrieval
    with large language models. Instead of relying entirely on knowledge
    learned during training, a RAG system retrieves relevant information
    from an external knowledge source.

    The retrieved information is added to the language model's prompt.
    This provides additional context that helps the model generate
    more relevant and grounded answers.

    A typical RAG pipeline contains document ingestion, text chunking,
    embedding generation, vector storage, retrieval, and response generation.
    """

    document = Document(
        document_id="rag_intro_001",
        content=content.strip(),
        source="rag_introduction.txt",
        metadata={"topic": "Retrieval-Augmented Generation"},
    )

    chunker = CharacterChunker(
        chunk_size=180,
        chunk_overlap=40,
    )

    chunks = chunker.chunk_document(document)

    print("\nPLUGRAG — CHUNKING EXPERIMENT")
    print("=" * 60)
    print(f"Original document length: {len(content.strip())}")
    print(f"Chunk size: {chunker.chunk_size}")
    print(f"Chunk overlap: {chunker.chunk_overlap}")
    print(f"Number of chunks: {len(chunks)}")

    for chunk in chunks:
        print(f"\n{'-' * 60}")
        print(f"Chunk ID: {chunk.chunk_id}")
        print(f"Position: {chunk.start_char}–{chunk.end_char}")
        print(f"Characters: {len(chunk.content)}")
        print(f"Content:\n{chunk.content}")


if __name__ == "__main__":
    main()