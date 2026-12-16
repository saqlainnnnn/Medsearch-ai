# 0005. Immutable, versioned index directories; incremental updates by content hash

- Status: Accepted
- Date: 2026-12-16

## Context

The first index was a single directory that was overwritten on every rebuild. This caused three problems:
- a crash mid-write left a corrupt index;
- there was no way back after a bad ingest;
- adding one PDF re-embedded the whole corpus.

The sample data also contained the same PDF under two names.

## Decision

- **One directory per index version** (`<UTC timestamp>-<hash>`), containing the FAISS index, BM25 corpus, chunks, `embeddings.npy`, `parents.jsonl` and a manifest. A directory is never modified after it is written.
- **Atomic switching.** A `CURRENT` file names the live version and is replaced atomically (write to a temp file, then `os.replace`). Readers never see a half-written index.
- **Rollback and pruning.** `python -m app.cli index rollback [version]` repoints `CURRENT`. The newest `INDEX_KEEP_VERSIONS` = 5 versions are kept.
- **Incremental update by SHA-256 of each PDF.** Unchanged documents reuse their chunks and stored embeddings. Renamed files are recognised by hash, and duplicate files are ingested once. A chunker or embedding-model change forces a full rebuild; `INDEX_SCHEMA_VERSION` and the chunker config live in the manifest.
- **Batch embedding.** All changed documents are embedded in one batched pass.

## Consequences

- Building an index costs disk (one full copy per version), which is fine at this scale. Content-addressed chunk storage would avoid the copies if the corpus grows.
- A no-op `ingest` writes nothing. Adding or removing one PDF embeds only that PDF.
- The API loads `CURRENT` at startup, so a rollback takes effect on restart; there is no hot reload. `/health` and the `medsearch_index_info` metric report which version is live.

## Alternatives considered

- **A vector database** (Qdrant, pgvector). Brings versioning-like features and scale, but adds a service to run for a corpus of hundreds of chunks. The `IndexStore` boundary keeps that move open.
- **Write-in-place with a lock.** Simpler, but gives no rollback and no protection against crashes mid-write.
