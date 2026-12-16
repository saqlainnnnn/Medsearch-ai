"""
Composition root: builds the production object graph from settings.

Wiring lives in one place so scripts, the API and the eval harness all
get the same components, and every class still takes its dependencies
through its constructor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.chunking.base import BaseChunker
from app.chunking.chunker import RecursiveChunker
from app.chunking.structured import SectionAwareChunker
from app.config.settings import Settings
from app.embeddings.embedder import SentenceTransformerEmbedder
from app.indexing.store import IndexStore
from app.ingestion.cleaner import MedicalTextCleaner
from app.ingestion.layout import StructuredPDFLoader
from app.ingestion.loader import BaseDocumentLoader, PDFDocumentLoader
from app.ingestion.parser import MedicalDocumentParser
from app.observability.metrics import Metrics
from app.retrieval.dense.faiss import FAISSDenseRetriever
from app.retrieval.hybrid.hybrid import HybridRetriever
from app.retrieval.hybrid.rrf import ReciprocalRankFusion
from app.retrieval.parents import ParentExpander, ParentStore
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.reranker.base import BaseReranker
from app.retrieval.sparse.bm25 import BM25Retriever
from app.schemas.index import ChunkerConfig
from app.services.indexing import IndexingService
from app.services.ingestion import IngestionService
from app.services.search import SearchService


@dataclass
class RetrievalComponents:
    embedder: SentenceTransformerEmbedder
    ingestion: IngestionService
    pipeline: RetrievalPipeline
    indexing: IndexingService
    parents: ParentStore


def build_loader(config: Settings) -> BaseDocumentLoader:
    return StructuredPDFLoader() if config.pdf_loader == "layout" else PDFDocumentLoader()


def build_chunker(config: Settings, embedder: SentenceTransformerEmbedder) -> BaseChunker:
    if config.chunker == "section":
        return SectionAwareChunker(
            token_counter=embedder,
            chunk_size=config.chunk_size_tokens,
            chunk_overlap=config.chunk_overlap_tokens,
            parent_size=config.parent_chunk_tokens,
            skip_back_matter=config.skip_back_matter,
            contextual_headers=config.contextual_headers,
        )
    return RecursiveChunker(
        token_counter=embedder,
        chunk_size=config.chunk_size_tokens,
        chunk_overlap=config.chunk_overlap_tokens,
    )


def index_config(chunker: BaseChunker, config: Settings) -> ChunkerConfig:
    """
    The chunker config recorded in the manifest, including the loader:
    the same chunker over differently extracted text is a different index.
    """
    base = chunker.config
    return base.model_copy(update={"options": {**base.options, "pdf_loader": config.pdf_loader}})


def build_retrieval_components(config: Settings) -> RetrievalComponents:
    """
    Build ingestion, the retrieval pipeline and index persistence.
    Loads the embedding model; does not load or build an index.
    """
    embedder = SentenceTransformerEmbedder(config.embedding_model)
    chunker = build_chunker(config, embedder)

    ingestion = IngestionService(
        loader=build_loader(config),
        cleaner=MedicalTextCleaner(),
        parser=MedicalDocumentParser(),
        chunker=chunker,
        embedder=embedder,
        embedding_batch_size=config.embedding_batch_size,
    )

    pipeline = RetrievalPipeline(
        embedder=embedder,
        retriever=HybridRetriever(
            dense_retriever=FAISSDenseRetriever(),
            sparse_retriever=BM25Retriever(),
            rrf=ReciprocalRankFusion(k=config.rrf_k),
        ),
    )

    parents = ParentStore()
    indexing = IndexingService(
        ingestion=ingestion,
        pipeline=pipeline,
        store=IndexStore(Path(config.index_dir), keep_versions=config.index_keep_versions),
        embedding_model=embedder.model_name,
        chunker_config=index_config(chunker, config),
        parents=parents,
    )

    return RetrievalComponents(
        embedder=embedder,
        ingestion=ingestion,
        pipeline=pipeline,
        indexing=indexing,
        parents=parents,
    )


def build_search_service(
    config: Settings,
    components: RetrievalComponents,
    reranker: BaseReranker,
    pipeline: RetrievalPipeline | None = None,
    candidate_k: int | None = None,
    final_k: int | None = None,
    parent_child: bool | None = None,
) -> SearchService:
    """
    The production search service: hybrid retrieval, reranking and, if
    enabled, parent-child expansion. Overrides exist for the eval.
    """
    use_parents = config.parent_child_retrieval if parent_child is None else parent_child
    return SearchService(
        retrieval_pipeline=pipeline or components.pipeline,
        reranker=reranker,
        candidate_k=candidate_k or config.top_k,
        final_k=final_k or (config.parent_top_k if use_parents else config.final_top_k),
        expander=ParentExpander(components.parents) if use_parents else None,
    )


def build_query_service(config: Settings, metrics: Metrics | None = None):
    """
    Everything /query needs: the current index (built from the source
    PDFs if missing or incompatible), reranker, LLM and the LangGraph
    workflow. Loads models; call once at startup.
    """
    from app.graph.builder import build_graph
    from app.llm.factory import create_llm
    from app.observability.llm import ObservedLLM
    from app.retrieval.reranker.cross_encoder import CrossEncoderReranker
    from app.services.generation import GenerationService
    from app.services.query import QueryService

    components = build_retrieval_components(config)
    manifest, _ = components.indexing.load_or_build(Path(config.raw_data_dir))
    search = build_search_service(
        config, components, reranker=CrossEncoderReranker(config.reranker_model)
    )
    graph = build_graph(
        search_service=search,
        generation_service=GenerationService(
            llm=ObservedLLM(create_llm(config), metrics=metrics)
        ),
    )
    return QueryService(graph, manifest, metrics=metrics)
