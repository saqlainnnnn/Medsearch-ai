# 0002. Label eval evidence with quotes, not chunk IDs

- Status: Accepted
- Date: 2026-12-15

## Context

Retrieval metrics need to know which retrieved items are relevant. The obvious label is "the relevant chunk IDs". But chunk IDs change whenever chunking changes, and changing chunking is exactly what Phase 2 does. A dataset keyed on chunk IDs would have to be relabelled for every chunker experiment, and the experiment would grade itself.

## Decision

Each example stores evidence as `{doc, page, text}`, where `text` is a verbatim quote from the page. Relevance is recomputed against whatever chunks the index under test holds.

A chunk is relevant to a quote when:
- both texts are NFKC-normalised, lowercased and have line-break hyphenation rejoined; and
- at least 60% of the quote's tokens fall inside 5-grams the chunk also contains; and
- the chunk comes from the same document.

The threshold and n-gram size are written into every results file.

## Consequences

- One dataset serves every chunking variant, including parent-child, where a much larger parent passage is matched the same way. That is what makes the ablation meaningful.
- A quote that straddles a chunk boundary still matches the chunk holding most of it (≥ 60%). If it is split evenly, neither half may match, which slightly penalises small chunks; the threshold was chosen with that in mind.
- The generator must produce exact quotes. The first automatic filter rejects quotes not found on the cited page (5 of 195 in the first full generation).
- nDCG credits only newly covered evidence, so overlapping chunks cannot inflate it.

## Alternatives considered

- **Chunk-ID labels.** Must be relabelled per chunker; rejected for the reason above.
- **Page-level labels.** Robust, but too coarse: a 900-word page holds several chunks, and any of them would count.
- **LLM-judged relevance per retrieved chunk.** Flexible, but costs a call per (question, chunk) pair and is itself noisy.
