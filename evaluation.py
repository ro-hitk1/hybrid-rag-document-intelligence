
"""Retrieval and answer-quality evaluation for the RAG pipeline."""

import json
import re

from langchain_core.prompts import ChatPromptTemplate


# ============================================================
# 1. EXISTING RETRIEVAL METRICS (PRESERVED)
# ============================================================


def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        return 0.0

    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant = set(relevant_ids)

    return (
        sum(item in relevant for item in retrieved)
        / len(retrieved)
    )



def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    return len(set(retrieved_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)

    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank

    return 0.0


# ============================================================
# 2. LLM-AS-A-JUDGE PROMPT
# ============================================================

EVALUATION_PROMPT = ChatPromptTemplate.from_template("""
You are an evaluator assessing a Retrieval-Augmented Generation (RAG) system.

Evaluate the answer using the question, retrieved context, and generated answer.

Give each metric a score from 1 to 5.

1. Faithfulness:
   Does the answer make claims supported by the retrieved context?
   1 = Mostly unsupported
   5 = Fully supported

2. Answer relevance:
   Does the answer directly and sufficiently address the question?
   1 = Irrelevant
   5 = Highly relevant

3. Context relevance:
   Is the retrieved context relevant to answering the question?
   1 = Mostly irrelevant
   5 = Highly relevant

Important:
- Judge only using the supplied question, context, and answer.
- Do not reward unsupported claims.
- If the answer correctly says it cannot answer from the context,
  do not penalize it merely for abstaining.
- Return valid JSON only.
- Include a short explanation for each score.

Question:
{question}

Retrieved context:
{context}

Generated answer:
{answer}

Return exactly this JSON structure:
{{
    "faithfulness": {{"score": 1, "reason": "explanation"}},
    "answer_relevance": {{"score": 1, "reason": "explanation"}},
    "context_relevance": {{"score": 1, "reason": "explanation"}}
}}
""")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def _response_to_text(response):
    """Convert an LLM response into plain text."""
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    return str(content)


def _parse_evaluation_response(response_text):
    """Extract and validate the evaluator's JSON response."""

    # Remove Markdown code fences if the model includes them.
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response_text.strip(),
        flags=re.IGNORECASE
    )

    # Extract JSON if additional text is returned.
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)

    if not match:
        raise ValueError(
            f"Could not find JSON in evaluator response: {response_text}"
        )

    result = json.loads(match.group())

    required_metrics = [
        "faithfulness",
        "answer_relevance",
        "context_relevance"
    ]

    for metric in required_metrics:
        if metric not in result:
            raise ValueError(f"Missing evaluation metric: {metric}")

        score = result[metric].get("score")

        if not isinstance(score, (int, float)) or not 1 <= score <= 5:
            raise ValueError(f"Invalid score for {metric}: {score}")

    return result


# ============================================================
# 4. ANSWER-QUALITY EVALUATION
# ============================================================

def evaluate_rag_answer(question, result, llm):
    """
    Evaluate one RAG answer using an LLM judge.

    Args:
        question: Original user question.
        result: Dictionary returned by rag.ask().
        llm: Existing ChatGroq model instance.

    Returns:
        Dictionary containing metric scores and explanations.
    """

    answer = result.get("answer", "")
    contexts = result.get("contexts", [])

    if isinstance(contexts, str):
        contexts = [contexts]

    context = "\n\n".join(contexts)

    if not answer.strip():
        raise ValueError("Cannot evaluate an empty answer.")

    if not context.strip():
        raise ValueError("Cannot evaluate without retrieved context.")

    messages = EVALUATION_PROMPT.invoke({
        "question": question,
        "context": context,
        "answer": answer
    })

    response = llm.invoke(messages)
    evaluation = _parse_evaluation_response(
        _response_to_text(response)
    )

    scores = {
        metric: evaluation[metric]["score"]
        for metric in (
            "faithfulness",
            "answer_relevance",
            "context_relevance"
        )
    }

    scores["overall_score"] = round(
        sum(scores.values()) / len(scores),
        2
    )

    scores["details"] = {
        metric: evaluation[metric]["reason"]
        for metric in (
            "faithfulness",
            "answer_relevance",
            "context_relevance"
        )
    }

    return scores


# ============================================================
# 5. PRINT EVALUATION RESULTS
# ============================================================

def print_evaluation(question, evaluation):
    """Display answer-quality evaluation results."""

    print("\n" + "=" * 60)
    print("RAG ANSWER QUALITY EVALUATION")
    print("=" * 60)

    print(f"\nQuestion: {question}")

    print("\nScores (1-5):")

    for metric in (
        "faithfulness",
        "answer_relevance",
        "context_relevance"
    ):
        print(f"{metric}: {evaluation[metric]}/5")

    print(f"\nOverall score: {evaluation['overall_score']}/5")

    print("\nEvaluation explanations:")

    for metric, reason in evaluation["details"].items():
        print(f"\n{metric}: {reason}")

    print("=" * 60)


# ============================================================
# 6. RETRIEVAL EVALUATION USING PDF PAGE GROUND TRUTH
# ============================================================

from pathlib import Path


def document_id(metadata):
    """
    Create a stable page-level identifier.

    This evaluation assumes one PDF per evaluation run.
    """
    source = metadata.get("source", "unknown")
    page = metadata.get("page", "unknown")

    filename = Path(str(source)).name
    return f"{filename}::page:{page}"



def evaluate_retrieval(sources, relevant_pages, pdf_path, k=4):
    """
    Evaluate retrieval using unique page IDs.

    Multiple retrieved chunks from the same page count as
    one retrieved page. The first occurrence determines rank.
    """

    import os

    filename = os.path.basename(pdf_path)

    # Convert retrieved chunk metadata into page IDs.
    retrieved_pages = []

    for metadata in sources:
        page = metadata.get("page")

        if page is None:
            continue

        page_id = f"{filename}::page:{page}"

        # Keep only the first occurrence of each page.
        if page_id not in retrieved_pages:
            retrieved_pages.append(page_id)

    # Convert relevant page numbers into page IDs.
    relevant_ids = {
        f"{filename}::page:{page}"
        for page in relevant_pages
    }

    # Evaluate only the first K unique retrieved pages.
    retrieved_at_k = retrieved_pages[:k]

    precision = precision_at_k(
        retrieved_at_k,
        relevant_ids,
        k
    )

    recall = recall_at_k(
        retrieved_at_k,
        relevant_ids,
        k
    )

    mrr = reciprocal_rank(
        retrieved_at_k,
        relevant_ids
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": mrr,
        "retrieved_pages": [
            metadata.get("page")
            for metadata in sources
            if metadata.get("page") is not None
        ],
        "unique_retrieved_pages": [
            int(page_id.rsplit(":", 1)[1])
            for page_id in retrieved_pages
        ],
        "relevant_pages": relevant_pages
    }



# ============================================================
# 7. CORRECT ABSTENTION EVALUATION
# ============================================================

def detects_abstention(answer):
    """
    Detect whether the generated answer explicitly abstains.

    This is a simple rule-based check, not a semantic classifier.
    """

    answer = answer.lower().strip()

    abstention_phrases = [
        "i don't know based on the provided document",
        "i do not know based on the provided document",
        "the provided document does not contain",
        "not available in the provided context",
        "cannot answer based on the provided document",
        "can't answer based on the provided document",
        "insufficient information in the provided context"
    ]

    return any(
        phrase in answer
        for phrase in abstention_phrases
    )


def evaluate_abstention(answer, expected_abstention):
    """
    Compare actual abstention with expected abstention.

    expected_abstention=True:
        The PDF does not contain the answer.

    expected_abstention=False:
        The PDF contains the answer.
    """

    actual_abstention = detects_abstention(answer)

    decision_correct = (
        actual_abstention == expected_abstention
    )

    return {
        "expected_abstention": expected_abstention,
        "actual_abstention": actual_abstention,
        "correct_abstention": (
            actual_abstention
            if expected_abstention
            else None
        ),
        "answerability_decision_correct": decision_correct
    }


# ============================================================
# 8. PRINT RETRIEVAL AND ABSTENTION RESULTS
# ============================================================

def print_retrieval_evaluation(metrics):
    print("\nRETRIEVAL EVALUATION")
    print("-" * 40)

    print(
        f"Precision@K: "
        f"{metrics['precision_at_k']:.2f}"
    )

    print(
        f"Recall@K: "
        f"{metrics['recall_at_k']:.2f}"
    )

    print(
        f"Reciprocal Rank: "
        f"{metrics['reciprocal_rank']:.2f}"
    )

    print(f"Retrieved pages: {metrics['retrieved_pages']}")
    print(f"Relevant pages: {metrics['relevant_pages']}")


def print_abstention_evaluation(metrics):
    print("\nABSTENTION EVALUATION")
    print("-" * 40)

    print(
        f"Expected abstention: "
        f"{metrics['expected_abstention']}"
    )

    print(
        f"Actual abstention: "
        f"{metrics['actual_abstention']}"
    )

    if metrics["correct_abstention"] is not None:
        print(
            f"Correct abstention: "
            f"{metrics['correct_abstention']}"
        )
    else:
        print("Correct abstention: Not applicable (answerable question)")

    print(
        f"Answerability decision correct: "
        f"{metrics['answerability_decision_correct']}"
    )
