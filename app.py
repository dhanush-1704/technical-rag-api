import json
import os
import re
import math
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

KB_PATH = os.getenv("KB_PATH", "knowledge_base.json")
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
    tokenized = [tokenize(p) for p in passages]
    document_frequency = {}
    for tokens in tokenized:
        for token in set(tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    state["passages"] = passages
    state["bm25"] = BM25Okapi(tokenized)
    state["tokenized"] = tokenized
    state["idf"] = {
        token: math.log(1 + (len(passages) - count + 0.5) / (count + 0.5))
        for token, count in document_frequency.items()
    }
    state["passage_sentences"] = [split_sentences(p) for p in passages]
    yield
    state.clear()

app = FastAPI(title="Knowledge Base RAG API", version="1.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

@app.get("/")
def root():
    return {"status": "ok", "passages": len(state.get("passages", [])), "endpoint": "POST /query"}

@app.get("/health")
def health():
    return {"status": "ok" if "bm25" in state else "starting"}

def normalize(values):
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.0 for _ in values]
    return [(x - lo) / (hi - lo) for x in values]

def query_coverage(q_tokens, doc_tokens):
    q = set(q_tokens)
    if not q:
        return 0.0
    d = set(doc_tokens)
    weights = [state["idf"].get(t, 1.0) for t in q]
    matched = sum(w for t, w in zip(q, weights) if t in d)
    return matched / max(1e-9, sum(weights))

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
        if len(chosen) == 3:
            break
    if not chosen:
        return None
    chosen.sort(key=lambda x: (-x[0], x[2]))
    return " ".join(item[1] for item in chosen)

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    question = req.question.strip()
    if not question or "bm25" not in state:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.0)
    q_tokens = tokenize(question)
    if not q_tokens:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.0)
    bm25_raw = state["bm25"].get_scores(q_tokens).tolist()
    bm25_norm = normalize(bm25_raw)
    coverage = [
        query_coverage(q_tokens, tokens)
        for tokens in state["tokenized"]
    ]
    hybrid = [0.72 * b + 0.28 * c for b, c in zip(bm25_norm, coverage)]
    order = sorted(range(len(hybrid)), key=lambda i: hybrid[i], reverse=True)
    best = hybrid[order[0]]
    best_coverage = coverage[order[0]]
    if best_coverage < 0.12 or best < 0.16:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.18)
    selected_ids = order[:req.top_k]
    selected = [(i, hybrid[i]) for i in selected_ids]
    scores = [round(max(0.0, min(1.0, hybrid[i])), 4) for i in selected_ids]
    answer = sentence_answer(question, selected)
    if answer is None:
        return QueryResponse(answer=None, sources=[], scores=[], confidence=0.18)
    second = hybrid[order[1]] if len(order) > 1 else 0.0
    margin = max(0.0, best - second)
    confidence = 0.55 + min(0.25, best * 0.25) + min(0.12, margin * 0.8)
    confidence = round(min(0.92, max(0.55, confidence)), 4)
    return QueryResponse(answer=answer, sources=selected_ids, scores=scores, confidence=confidence)
