"""
Composition root: builds the production object graph from settings.

Wiring lives in one place so scripts, the API and the eval harness all
get the same components, and every class still takes its dependencies
through its constructor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.chunking.chunker import RecursiveChunker
from app.config.settings import Settings
from app.embeddings.embedder import SentenceTransformerEmbedder
from app.indexing.store import IndexStore
from app.ingestion.cleaner import MedicalTextCleaner
from app.ingestion.loader import PDFDocumentLoader
from app.ingestion.parser import MedicalDocumentParser
from app.retrieval.dense.faiss import FAISSDenseRetriever
from app.retrieval.hybrid.hybrid import HybridRetriever
from app.retrieval.hybrid.rrf import ReciprocalRankFusion
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.sparse.bm25 import BM25Retriever
from app.services.indexing import IndexingService
from app.services.ingestion import IngestionService


@dataclass
class RetrievalComponents:
    embedder: SentenceTransformerEmbedder
    ingestion: IngestionService
    pipeline: RetrievalPipeline
    indexing: IndexingService


def build_retrieval_components(config: Settings) -> RetrievalComponents:
    """
    Build ingestion, the retrieval pipeline and index persistence.
    Loads the embedding model; does not load or build an index.
    """
    embedder = SentenceTransformerEmbedder(config.embedding_model)

    chunker = RecursiveChunker(
        token_counter=embedder,
        chunk_size=config.chunk_size_tokens,
        chunk_overlap=config.chunk_overlap_tokens,
    )

    ingestion = IngestionService(
        loader=PDFDocumentLoader(),
        cleaner=MedicalTextCleaner(),
        parser=MedicalDocumentParser(),
        chunker=chunker,
        embedder=embedder,
    )

    pipeline = RetrievalPipeline(
        embedder=embedder,
        hybrid_retriever=HybridRetriever(
            dense_retriever=FAISSDenseRetriever(),
            sparse_retriever=BM25Retriever(),
            rrf=ReciprocalRankFusion(k=config.rrf_k),
        ),
    )

    indexing = IndexingService(
        ingestion=ingestion,
        pipeline=pipeline,
        store=IndexStore(Path(config.index_dir)),
        embedding_model=embedder.model_name,
        chunker_config=chunker.config,
    )

    return RetrievalComponents(
        embedder=embedder,
        ingestion=ingestion,
        pipeline=pipeline,
        indexing=indexing,
    )
