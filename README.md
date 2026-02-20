# AI RAG Docs Assistant

Local-doc RAG API starter using lightweight retrieval.

## Endpoints
- `GET /health`
- `POST /ingest` with raw text
- `POST /ask` with question
- `POST /load_docs` to ingest markdown files from `docs/`

## Quick start
```bash
pip install -r requirements.txt
uvicorn rag_app.main:app --reload --app-dir src
```

## Test
```bash
pytest -q
```

## Notes
This MVP uses bag-of-words cosine similarity for retrieval so it runs without external APIs.