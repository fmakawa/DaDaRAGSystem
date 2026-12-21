"""Puls-Events RAG — a small, honest reference implementation.

Pipeline: OpenAgenda public events -> clean -> chunk -> embed -> Faiss -> retrieve -> Mistral chat.
Read docs/ARCHITECTURE.md for the why; each module's top comment explains the one decision it owns.
"""

__version__ = "0.1.0"
