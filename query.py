"""Optional LLM-based query rewriting."""
def rewrite_query(question, llm):
    prompt = f"""
Rewrite the question as a concise search query.
Preserve exact names, identifiers, numbers and technical terms.
Return only the rewritten query.

Question: {question}
"""
    result = llm.invoke(prompt)
    return result.content.strip()
