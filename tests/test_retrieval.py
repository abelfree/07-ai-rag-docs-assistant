from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_app.retrieval import chunk_text, top_k


def test_chunk_text_non_empty() -> None:
    chunks = chunk_text("one two three four five", max_tokens=2, overlap=0)
    assert len(chunks) == 3


def test_retrieval_returns_relevant() -> None:
    chunks = ["telegram bot onboarding", "postgres replication guide", "frontend css animations"]
    out = top_k("how to build telegram bot", chunks, k=1)
    assert out[0] == "telegram bot onboarding"