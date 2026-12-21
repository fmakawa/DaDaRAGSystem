"""Ask the index a question from the command line (no server needed).

    python scripts/ask.py "Quels concerts à Lyon ce mois-ci ?"

Handy for sanity-checking retrieval before wiring up the API.
"""
import sys

import _bootstrap  # noqa: F401

from puls_rag.config import get_settings
from puls_rag.embeddings import get_embeddings
from puls_rag.index import load
from puls_rag.rag import RagChain, default_llm


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python scripts/ask.py "your question"')
        raise SystemExit(2)
    question = " ".join(sys.argv[1:])

    s = get_settings()
    store = load(get_embeddings(s), s)
    chain = RagChain(store, default_llm(s), s.retrieve_k, language=s.answer_language)
    result = chain.ask(question)

    print("\n" + result.answer + "\n")
    print("Sources:")
    for src in result.sources:
        print(f"  - {src['title']} ({src['city']}, {src['date']}) {src['url']}")


if __name__ == "__main__":
    main()
