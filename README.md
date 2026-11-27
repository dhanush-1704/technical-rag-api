---
title: Technical Knowledge RAG API
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Technical Knowledge RAG API

FastAPI retrieval service for the 50-passage technical knowledge base.

## Endpoint

`POST /query`

Request:
```json
{"question": "How does Raft handle a network partition?", "top_k": 3}
```

Response:
```json
{"answer": "…", "sources": [0], "scores": [0.8], "confidence": 0.8}
```

The service uses normalized Sentence Transformers embeddings plus BM25 lexical retrieval.
Answers are extractive: returned statements are taken from retrieved passages rather than generated from unsupported assumptions.
