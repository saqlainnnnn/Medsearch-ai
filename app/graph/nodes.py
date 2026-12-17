from __future__ import annotations

from app.graph.state import GraphState
from app.observability.tracing import get_tracer
from app.services.generation import GenerationService
from app.services.search import SearchService


class SearchNode:
    """
    LangGraph node responsible for document retrieval.
    """

    def __init__(
        self,
        search_service: SearchService,
    ) -> None:
        self._search_service = search_service

    def __call__(
        self,
        state: GraphState,
    ) -> GraphState:
        """
        Execute retrieval.
        """
        with get_tracer().span("search", kind="retriever") as span:
            retrieval_result = self._search_service.search(
                state["query"],
            )
            span.update(
                output=[
                    {
                        "chunk_id": c.chunk.chunk_id,
                        "source": c.chunk.source_title,
                        "page": c.chunk.page_number,
                        "score": round(c.retrieval_score, 4),
                    }
                    for c in retrieval_result.retrieved_chunks
                ],
                metadata={"retrieved": len(retrieval_result.retrieved_chunks)},
            )

        return {
            "retrieval_result": retrieval_result,
        }


class GenerationNode:
    """
    LangGraph node responsible for answer generation.
    """

    def __init__(
        self,
        generation_service: GenerationService,
    ) -> None:
        self._generation_service = generation_service

    def __call__(
        self,
        state: GraphState,
    ) -> GraphState:
        """
        Generate the final answer.
        """
        with get_tracer().span("generate", kind="chain") as span:
            answer = self._generation_service.generate(
                state["retrieval_result"],
            )
            span.update(
                metadata={
                    "grounded": answer.grounded,
                    "citations": [c.context_index for c in answer.citations],
                }
            )

        return {
            "answer": answer,
        }
