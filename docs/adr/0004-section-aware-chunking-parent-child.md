# 0004. Section-aware chunking with contextual headers; parent-child as a measured toggle

- Status: Accepted
- Date: 2026-12-16

## Context

The first version split page text into fixed 256-token windows. On these guideline PDFs that caused four problems:
- chunks mixed the end of one section with the start of the next;
- running headers and footers repeated in every chunk;
- tables of contents and reference lists were indexed as content;
- tiny 1–5-token chunks were left over from page breaks.

A chunk also lost the context that made it findable. "Screen annually" means little without "Retinopathy > Screening" above it.

## Decision

- **Layout-aware loading** (PyMuPDF spans). Headings are detected from font size and weight, with filters for captions, author lines and sentence-like lines. Running headers and footers are removed: a line counts as one if it has the same digit-normalised text at the same position on at least 30% of pages.
- **Section-aware chunking** (`SectionAwareChunker`):
  - chunks never cross a section boundary;
  - small sections are merged;
  - back matter (references, acknowledgements) and dot-leader tables of contents are skipped;
  - children are 256 tokens with a 32-token overlap, grouped under parents of about 1024 tokens.
- **Contextual headers.** Each chunk is indexed as "doc title > last two heading levels" plus its text. The header goes into the BM25 and embedding input (`index_text`) only. The LLM sees the plain chunk, and citations point at its page.
- **Parent-child retrieval is a toggle, off by default** (`PARENT_CHILD_RETRIEVAL`). Search and rerank run over children; each hit is then replaced by its parent passage (deduplicated) and `PARENT_TOP_K` = 3 parents go to the LLM. It stays off until the eval shows a gain that justifies about 4× the context tokens per hit. The results report `Tokens@k` for exactly this comparison.

## Consequences

- The same corpus gives 401 chunks (and 166 parents) instead of 508. Tiny fragments are merged into their neighbours; in Guiding-Principles the median chunk is 178 tokens and the smallest 48.
- Heading detection uses heuristics tuned on three PDFs. A new document family (two-column journals, scanned PDFs) will need checking; scanned PDFs need OCR, which is not implemented.
- Known gap: appendix questionnaires (NNDS 2016, pages 60–94) are indexed as content. About 23% of the generated eval candidates came from them; they are low-value for medical QA.
- The ablation (plain/recursive, layout/recursive, section without headers, section with headers, plus parent-child) isolates each change; see the README results.

## Alternatives considered

- **Semantic chunking** (split where embedding similarity drops). Adds an embedding pass per sentence and ignores the explicit structure these documents already have.
- **Bigger fixed chunks.** Fewer boundary cuts, but dilutes the embedding and spends LLM context on irrelevant text.
- **Parent-child always on.** Increases recall per hit at a context cost; whether it is worth it is an empirical question, so it ships as a toggle.
