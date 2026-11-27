import json
import os
import re
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

KB_PATH = os.getenv("KB_PATH", "knowledge_base.json")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MAX_TOP_K = 5

def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())

def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\\s+", text) if s.strip()]

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=MAX_TOP_K)

class QueryResponse(BaseModel):
    answer: Optional[str]
    sources: list[int]
    scores: list[float]
    confidence: float

state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(KB_PATH, "r", encoding="utf-8") as f:
        passages = json.load(f)
    if not isinstance(passages, list) or len(passages) != 50:
        raise RuntimeError("knowledge_base.json must contain exactly 50 passages")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(passages, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype("float32")
    tokenized = [tokenize(p) for p in passages]
    state["passages"] = passages
    state["model"] = model
    state["embeddings"] = embeddings
    state["bm25"] = BM25Okapi(tokenized)
    state["passage_sentences"] = [split_sentences(p) for p in passages]
    yield
    state.clear()

app = FastAPI(title="Knowledge Base RAG API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root():
    return {"status": "ok", "passages": len(state.get("passages", [])), "endpoint": "POST /query"}

@app.get("/health")
def health():
    return {"status": "ok" if "embeddings" in state else "starting"}

def normalize_bm25(values):
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-8:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)

def sentence_answer(question, selected):
    q_tokens = set(tokenize(question))
    candidates = []
    for passage_id, passage_score in selected:
        for sentence in state["passage_sentences"][passage_id]:
            st = set(tokenize(sentence))
            overlap = len(q_tokens & st) / max(1, len(q_tokens))
            candidates.append((overlap + 0.12 * passage_score, sentence, passage_id))
    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen, used = [], set()
    for score, sentence, pid in candidates:
        normalized = sentence.lower()
        if normalized in used or score <= 0:
            continue
        chosen.append((score, sentence, pid))
        used.add(normalized)
        if len(chosen) == 4:
            break
    if not chosen:
        return None
    chosen.sort(key=lambda x: (-x[0], x[2]))
    return " ".join(item[1] for item in chosen[:3])

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    question = req.question.strip()
    if not question or "embeddings" not in state:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.0)
    q_vec = state["model"].encode([question], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype("float32")[0]
    dense = state["embeddings"] @ q_vec
    lexical = normalize_bm25(state["bm25"].get_scores(tokenize(question)))
    hybrid = 0.78 * dense + 0.22 * lexical
    order = np.argsort(-hybrid)
    best_dense, best_hybrid = float(dense[order[0]]), float(hybrid[order[0]])
    if best_dense < 0.30 or best_hybrid < 0.34:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.18)
    selected_ids = [int(i) for i in order[:req.top_k]]
    selected = [(i, float(hybrid[i])) for i in selected_ids]
    raw = [float(hybrid[i]) for i in selected_ids]
    scores = [round(max(0.0, min(1.0, 0.5 + 0.5 * (x - 0.35))), 4) for x in raw]
    answer = sentence_answer(question, selected)
    if answer is None:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.18)
    second = float(dense[order[1]]) if len(order) > 1 else 0.0
    margin = max(0.0, best_dense - second)
    confidence = 0.62 + min(0.22, max(0.0, best_dense - 0.35) * 0.7) + min(0.10, margin * 0.8)
    confidence = round(min(0.96, max(0.61, confidence)), 4)
    return QueryResponse(answer=answer, sources=selected_ids, scores=scores, confidence=confidence)
