from __future__ import annotations

import logging

from app.core.timing import timed
from app.llm.base import BaseLLM
from app.llm.exceptions import LLMError
from app.prompts.medical_prompt import build_medical_prompt
from app.schemas.api import Citation, MedicalAnswer
from app.schemas.retrieval import RetrievalResult
from app.services.citations import parse_citations, strip_reasoning

logger = logging.getLogger(__name__)


class GenerationService:
    """
    Generates evidence-grounded medical answers.
    """

    def __init__(
        self,
        llm: BaseLLM,
    ) -> None:
        self._llm = llm

    def generate(
        self,
        retrieval_result: RetrievalResult,
    ) -> MedicalAnswer:
        """
        Generate a medical answer from retrieved evidence.

        Contexts are numbered [1]..[n] in the prompt. Only contexts the
        answer actually cites with [n] markers come back as citations,
        in order of first use. Markers outside 1..n are logged and
        dropped.
        """

        contexts = retrieval_result.retrieved_chunks

        prompt = build_medical_prompt(
            question=retrieval_result.query.query,
            contexts=contexts,
        )

        with timed("llm"):
            response = self._llm.complete(prompt)

        answer = strip_reasoning(response.text)

        if not answer:
            # Usually a reasoning model that used its whole token budget
            # thinking. Returning the reasoning as the answer would be worse.
            raise LLMError(
                "The model returned reasoning but no answer; "
                "consider raising LLM_MAX_TOKENS."
            )

        parsed = parse_citations(answer, n_contexts=len(contexts))

        if parsed.invalid:
            logger.warning(
                "Answer cited %d context(s) that do not exist: %s (n=%d)",
                len(parsed.invalid),
                parsed.invalid,
                len(contexts),
            )

        citations = [
            Citation(
                context_index=index,
                chunk_id=contexts[index - 1].chunk.chunk_id,
                source_title=contexts[index - 1].chunk.source_title or "Unknown",
                page_number=contexts[index - 1].chunk.page_number,
                page_end=contexts[index - 1].chunk.page_end,
                section=contexts[index - 1].chunk.section,
            )
            for index in parsed.used
        ]

        return MedicalAnswer(
            answer=answer,
            citations=citations,
            grounded=bool(citations),
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            llm_cached=response.cached,
        )
