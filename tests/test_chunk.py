from langchain_core.documents import Document

from puls_rag.chunk import chunk


def test_short_doc_stays_one_chunk():
    docs = [Document(page_content="Un court événement.", metadata={"uid": "x"})]
    out = chunk(docs, chunk_size=200, chunk_overlap=40)
    assert len(out) == 1
    assert out[0].metadata["n_chunks"] == 1
    assert out[0].metadata["chunk"] == 0


def test_long_doc_splits_and_preserves_metadata():
    body = ". ".join(f"Phrase numéro {i} de cet événement long" for i in range(60))
    docs = [Document(page_content=body, metadata={"uid": "y", "city": "Lyon"})]
    out = chunk(docs, chunk_size=200, chunk_overlap=40)
    assert len(out) > 1
    assert all(c.metadata["uid"] == "y" and c.metadata["city"] == "Lyon" for c in out)
    assert all(c.metadata["n_chunks"] == len(out) for c in out)
    assert [c.metadata["chunk"] for c in out] == list(range(len(out)))
