# Knowledge base

## Pipeline

`Ingestor.parse_md` → `chunk` (Go `title_chunker`) → `overlap_chunks` → `embed_chunk_with_metadata` (`Embedder` → OpenSearch).

## Binary

`agent/bin/title_chunker` (gitignored). Set `TITLE_CHUNKER_BIN` if needed.

## Index

`OPENSEARCH_KB_INDEX` (default `supersupport_kb`), embeddings `openai/text-embedding-3-large` (3072-d).

## Retrieval

`Retriever.retrieve(query=..., metadata=...)` — **OR** of metadata / full-text / knn; any one signal is enough.

## Ingest script

```bash
cd agent && source .venv/bin/activate
export PYTHONPATH=$PWD
python scripts/ingest_kb.py ../data/about.md ../data/pricing.md
# or: python scripts/ingest_kb.py --all-data
```
