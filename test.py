
"""
Simple Advanced RAG Question-Answering Interface
"""

import argparse

from config import RAGConfig
from pipeline import RAGPipeline


def main():

    parser = argparse.ArgumentParser(
        description="Ask questions about your PDF using Advanced RAG"
    )

    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to your PDF file"
    )

    parser.add_argument(
        "--chunking",
        default="recursive",
        choices=["recursive", "semantic", "parent"]
    )

    parser.add_argument(
        "--retrieval",
        default="hybrid",
        choices=["vector", "keyword", "hybrid"]
    )

    args = parser.parse_args()

    # Initialize RAG configuration
    config = RAGConfig(
        chunking_strategy=args.chunking,
        retrieval_mode=args.retrieval,
        enable_reranking=True,
        enable_embedding_cache=True
    )

    # Initialize RAG pipeline
    rag = RAGPipeline(config)

    print("\nInitializing Advanced RAG...")
    print("Loading PDF:", args.pdf)

    # Ingest and index PDF
    rag.ingest([args.pdf])
    rag.index()

    print("\nPDF indexed successfully!")
    print("\nYou can now ask questions about your PDF.")
    print("Type 'exit' to stop.\n")

    # Interactive question-answering loop
    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("\nExiting Advanced RAG.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:
            result = rag.ask(question)

            print("\n" + "=" * 70)
            print("ANSWER")
            print("=" * 70)

            print(result["answer"])

            print("\n" + "=" * 70)
            print("SOURCES")
            print("=" * 70)

            for source in result.get("sources", []):
                print(
                    f"File: {source.get('source', 'Unknown')} | "
                    f"Page: {source.get('page', 'Unknown')}"
                )

            print("=" * 70)

        except Exception as e:
            print("\nError generating answer:", str(e))


if __name__ == "__main__":
    main()
