"""The ATS/IDSA guideline text is copyrighted, so it is not in this repository.

Tests that need it are skipped until the guideline PDF is placed at src/rag/ATS.pdf (see README).
"""
import pytest

from src import config as C
from src import guideline_retriever as G


@pytest.fixture(autouse=True)
def _skip_without_guideline(monkeypatch):
    if not (C.FAISS_INDEX.exists() or C.GUIDELINE_PDF.exists() or C.LEGACY_CHUNKS.exists()):
        monkeypatch.setattr(G, "_load_chunks", lambda: pytest.skip("guideline text not available (see README)"))
