"""Small application entry point. Keep pipeline logic out of this file."""
import argparse
from config import RAGConfig
from pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="Modular RAG question answering")
    parser.add_argument("files", nargs="+", help="Input PDF/HTML/DOCX/TXT/image files")
    parser.add_argument("--question", required=True)
    parser.add_argument("--chunking", choices=["recursive", "semantic", "parent"],
                        default="recursive")
    parser.add_argument("--retrieval", choices=["vector", "keyword", "hybrid"],
                        default="hybrid")
    args = parser.parse_args()

    config = RAGConfig(
        chunking_strategy=args.chunking,
        retrieval_mode=args.retrieval
    )
    rag = RAGPipeline(config)
    rag.ingest(args.files)
    rag.index()
    result = rag.ask(args.question)

    print("\nANSWER\n", result["answer"])
    print("\nSOURCES\n", result["sources"])

if __name__ == "__main__":
    main()
