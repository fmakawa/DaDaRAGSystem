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
