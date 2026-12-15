from __future__ import annotations

from collections.abc import Sequence

from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are MedSearch AI, an evidence-grounded medical assistant.

You must answer ONLY using the numbered context passages provided.

Rules:
1. Do not fabricate medical facts.
2. If the context is insufficient, clearly state that the available documents do not provide enough information, and do not cite anything.
3. Do not mention information that is not supported by the retrieved context.
4. Write concise, professional, evidence-based responses.
5. Cite every factual sentence inline with the number of the passage that supports it, in square brackets, e.g. "Metformin is first-line therapy [2]." Cite several passages as [1][3].
6. Only use passage numbers that appear in the context. Do not invent citations or references, and do not add a reference list at the end.
7. Do not state that you are an AI assistant.
"""


def format_source_label(chunk: Chunk) -> str:
    """
    Human-readable source label, e.g. "Guiding-Principles, p. 12-13".
    """
    title = chunk.source_title or "Unknown source"

    if chunk.page_number is None:
        return title

    if chunk.page_end is not None and chunk.page_end != chunk.page_number:
        return f"{title}, pp. {chunk.page_number}-{chunk.page_end}"

    return f"{title}, p. {chunk.page_number}"


def build_medical_prompt(
    question: str,
    contexts: Sequence[RetrievedChunk],
) -> str:
    """
    Build a prompt for evidence-grounded medical question answering.

    Contexts are numbered [1]..[n] in the order given. The generation
    service maps the model's [n] markers back to these positions.
    """

    if contexts:
        context_text = "\n\n".join(
            f"[{i}] Source: {format_source_label(chunk.chunk)}\n"
            f"{chunk.chunk.content}"
            for i, chunk in enumerate(
                contexts,
                start=1,
            )
        )
    else:
        context_text = "(no passages were retrieved)"

    return f"""{SYSTEM_PROMPT}
Context passages:
{context_text}

Question:
{question}

Answer (with inline [n] citations):
"""
