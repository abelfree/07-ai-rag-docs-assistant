from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from rag_app.retrieval import chunk_text, top_k

app = FastAPI(title="AI RAG Docs Assistant", version="0.1.0")

STORE: list[str] = []


class IngestIn(BaseModel):
    text: str


class AskIn(BaseModel):
    question: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(payload: IngestIn) -> dict[str, int]:
    global STORE
    STORE.extend(chunk_text(payload.text))
    return {"chunks": len(STORE)}


@app.post("/ask")
def ask(payload: AskIn) -> dict[str, object]:
    contexts = top_k(payload.question, STORE, k=3)
    answer = " ".join(contexts)[:500]
    return {"answer": answer, "contexts": contexts}


@app.post("/load_docs")
def load_docs(path: str = "docs") -> dict[str, int]:
    global STORE
    for p in Path(path).glob("*.md"):
        STORE.extend(chunk_text(p.read_text(encoding="utf-8")))
    return {"chunks": len(STORE)}