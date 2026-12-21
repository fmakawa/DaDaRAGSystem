"""Split cleaned Documents into embedding-sized chunks.

WHY chunk at all: embedding models have a token ceiling and, more importantly, a long document
averages its meaning into one vector — a question about one line in a 2,000-word page retrieves badly.
Chunks give each passage its own vector.

WHY RecursiveCharacterTextSplitter: it splits on paragraph -> line -> sentence -> word boundaries in
that order, so a chunk breaks at the most semantic boundary that fits, not mid-word. Overlap carries a
little context across the cut so a sentence spanning a boundary is still findable from either side.

WHY most events still produce ONE chunk: an OpenAgenda event body is usually < chunk_size. That is
fine and intended — chunking matters for the long-description outliers; for the rest it is a no-op that
keeps the code path uniform. We do NOT special-case short docs (the merge-gate rule: three similar
lines beats a premature helper).

Metadata is preserved on every chunk by the splitter, and we add `chunk` / `n_chunks` so an answer can
say "part 2 of 3 of <event>" if it ever needs to.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,  # character length; good enough and model-agnostic for a POC
    )
    out: list[Document] = []
    for doc in docs:
        pieces = splitter.split_documents([doc])
        n = len(pieces)
        for i, piece in enumerate(pieces):
            piece.metadata = {**piece.metadata, "chunk": i, "n_chunks": n}
            out.append(piece)
    return out
