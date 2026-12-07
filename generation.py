
"""Groq chat model, grounded prompt and answer generation."""

import re
from pathlib import PureWindowsPath, Path

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


def create_llm(config):
    if not config.groq_api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    return ChatGroq(
        model=config.llm_model,
        groq_api_key=config.groq_api_key,
        temperature=config.temperature
    )


def create_prompt():
    return ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the answer is not available in the context, say:
"I don't know based on the provided document."

Instructions:
- Give a clear, direct, well-structured answer.
- Do not include file paths, filenames, page citations, or source labels.
- Do not invent facts.
- Do not mention internal retrieval or system details.

Context:
{context}

Question:
{question}

Answer:
""")


def format_context(documents):
    """Pass document text only; keep source metadata out of the LLM prompt."""
    parts = []

    for doc in documents:
        content = (doc.page_content or "").strip()

        if content:
            parts.append(content)

    return "\n\n".join(parts)


def clean_answer(answer):
    """Remove accidental filesystem-path citations from generated text."""
    answer = str(answer or "")

    # Remove bracketed Windows or Unix temporary-file citations.
    answer = re.sub(
        r"\[[^\]]*(?:[A-Za-z]:\\|/tmp/|/var/folders/)[^\]]*\]",
        "",
        answer
    )

    # Remove excess whitespace left behind.
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)

    return answer.strip()


def clean_source_metadata(documents):
    """Return only the metadata needed for the Sources section."""
    sources = []
    seen = set()

    for doc in documents:
        metadata = doc.metadata or {}

        raw_source = str(metadata.get("source", "Document"))
        normalized = raw_source.replace("\\", "/")
        filename = normalized.rsplit("/", 1)[-1]

        page = metadata.get("page")

        source = {
            "source": filename or "Document",
            "page": page
        }

        key = (source["source"], str(page))

        if key not in seen:
            sources.append(source)
            seen.add(key)

    return sources


def generate_answer(question, documents, llm, prompt):
    context = format_context(documents)

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(messages)

    return {
        "answer": clean_answer(response.content),
        "contexts": [doc.page_content for doc in documents],
        "sources": clean_source_metadata(documents)
    }
