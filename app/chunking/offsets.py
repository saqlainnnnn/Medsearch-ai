from __future__ import annotations

from collections.abc import Iterable

from app.chunking.exceptions import ChunkingError


def locate_pieces(
    pieces: Iterable[str],
    text: str,
    base_offset: int = 0,
) -> list[tuple[int, str]]:
    """
    (absolute start, piece) for each piece a splitter cut from `text`.

    LangChain's splitters strip whitespace but never rewrite text, so
    every piece is a substring of `text`, in order. Overlapping pieces
    start after the previous start, so the search resumes just past it.
    (The splitter's own add_start_index is wrong with token-measured
    overlap, which is why offsets are found here.)

    Raises
    ------
    ChunkingError
        If a piece is not found, i.e. the splitter rewrote text.
    """
    located: list[tuple[int, str]] = []
    search_from = 0
    for index, piece in enumerate(pieces):
        start = text.find(piece, search_from)
        if start == -1:
            raise ChunkingError(f"Chunk {index} not found in document content.")
        located.append((base_offset + start, piece))
        search_from = start + 1
    return located
