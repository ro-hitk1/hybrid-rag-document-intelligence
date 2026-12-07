
"""Compare RAG retrieval performance at different K values."""

import argparse

from config import RAGConfig
from pipeline import RAGPipeline
from evaluation import (
    evaluate_rag_answer,
    evaluate_retrieval,
    evaluate_abstention,
    print_evaluation,
    print_retrieval_evaluation,
    print_abstention_evaluation
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF document"
    )

    args = parser.parse_args()

    # Retrieval configurations to compare.
    k_values = [2, 4, 6]

    test_cases = [
        {
            "question": "What is the CAP theorem?",
            "relevant_pages": [2],
            "expected_abstention": False
        },
        {
            "question": "Explain how MapReduce works.",
            "relevant_pages": [5],
            "expected_abstention": False
        },
        {
            "question": "What is the difference between GFS and HDFS?",
            "relevant_pages": [1, 2],
            "expected_abstention": False
        },
        {
            "question": "Explain the role of YARN in Hadoop.",
            "relevant_pages": [5],
            "expected_abstention": False
        },
        {
            "question": "What is the capital of Japan?",
            "relevant_pages": [],
            "expected_abstention": True
        }
    ]

    comparison_results = {}

    for k in k_values:

        print("\n\n")
        print("=" * 60)
        print(f"RUNNING EVALUATION WITH K = {k}")
        print("=" * 60)

        config = RAGConfig(
            chunking_strategy="recursive",
            retrieval_mode="hybrid",
            enable_reranking=True,
            enable_embedding_cache=True,
            final_top_k=k
        )

        rag = RAGPipeline(config)

        print("\nLoading document...")
        rag.ingest([args.pdf])

        print("Creating index...")
        rag.index()

        answer_scores = []
        retrieval_scores = []
        abstention_scores = []

        for case in test_cases:

            question = case["question"]

            print("\n\nQUESTION:", question)

            result = rag.ask(question)

            # Answer quality evaluation.
            evaluation = evaluate_rag_answer(
                question=question,
                result=result,
                llm=rag.llm
            )

            print_evaluation(question, evaluation)

            answer_scores.append(evaluation)

            # Retrieval evaluation.
            retrieval = evaluate_retrieval(
                sources=result["sources"],
                relevant_pages=case["relevant_pages"],
                pdf_path=args.pdf,
                k=k
            )

            print_retrieval_evaluation(retrieval)

            # Exclude unanswerable questions from retrieval averages.
            if case["relevant_pages"]:
                retrieval_scores.append(retrieval)

            # Abstention evaluation.
            abstention = evaluate_abstention(
                answer=result["answer"],
                expected_abstention=case["expected_abstention"]
            )

            print_abstention_evaluation(abstention)

            abstention_scores.append(abstention)

        # Calculate average answer-quality metrics.
        answer_metrics = [
            "faithfulness",
            "answer_relevance",
            "context_relevance",
            "overall_score"
        ]

        answer_average = {
            metric: sum(
                item[metric] for item in answer_scores
            ) / len(answer_scores)
            for metric in answer_metrics
        }

        # Calculate retrieval averages.
        retrieval_metrics = [
            "precision_at_k",
            "recall_at_k",
            "reciprocal_rank"
        ]

        retrieval_average = {
            metric: sum(
                item[metric] for item in retrieval_scores
            ) / len(retrieval_scores)
            for metric in retrieval_metrics
        }

        # Calculate abstention metrics.
        correct_abstentions = sum(
            item["correct_abstention"] is True
            for item in abstention_scores
        )

        expected_abstentions = sum(
            item["expected_abstention"]
            for item in abstention_scores
        )

        correct_decisions = sum(
            item["answerability_decision_correct"]
            for item in abstention_scores
        )

        abstention_average = {
            "correct_abstention_rate": (
                correct_abstentions / expected_abstentions
                if expected_abstentions else 0.0
            ),
            "answerability_accuracy": (
                correct_decisions / len(abstention_scores)
            )
        }

        comparison_results[k] = {
            "answer": answer_average,
            "retrieval": retrieval_average,
            "abstention": abstention_average
        }

    # Final comparison.
    print("\n\n")
    print("=" * 75)
    print("FINAL COMPARISON: DIFFERENT TOP-K VALUES")
    print("=" * 75)

    print(
        f"\n{'Metric':<28}"
        f"{'K=2':>12}"
        f"{'K=4':>12}"
        f"{'K=6':>12}"
    )

    print("-" * 64)

    metrics_to_display = [
        ("Answer quality", "answer", "overall_score"),
        ("Faithfulness", "answer", "faithfulness"),
        ("Answer relevance", "answer", "answer_relevance"),
        ("Context relevance", "answer", "context_relevance"),
        ("Precision@K", "retrieval", "precision_at_k"),
        ("Recall@K", "retrieval", "recall_at_k"),
        ("Reciprocal rank", "retrieval", "reciprocal_rank"),
        ("Correct abstention rate", "abstention", "correct_abstention_rate"),
        ("Answerability accuracy", "abstention", "answerability_accuracy")
    ]

    for label, category, metric in metrics_to_display:

        print(f"{label:<28}", end="")

        for k in k_values:

            score = comparison_results[k][category][metric]

            print(f"{score:>12.2f}", end="")

        print()

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
