"""Campus Policy Finder API."""
import os
from pathlib import Path
from typing import List

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .answering import answer_question
from .corpus import load_corpus
from .retriever import Retriever

ROOT = Path(os.environ.get("HANDBOOK_DIR", Path(__file__).resolve().parents[2] / "data" / "handbooks"))

app = FastAPI(title="Campus Policy Finder", version="2.0.0",
              description="Answers questions from public college handbooks and cites the PDF page.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

_state = {}


def get_retriever() -> Retriever:
    if "r" not in _state:
        passages = load_corpus(ROOT)
        if os.environ.get("RETRIEVAL_MODE", "hybrid") == "bm25":
            _state["r"] = Retriever(passages)
        else:
            from .embeddings import embed_passages, embed_query
            dense = embed_passages([p.text for p in passages], ROOT.parent / "cache")
            _state["r"] = Retriever(passages, dense=dense, embed_query=embed_query)
    return _state["r"]


class Citation(BaseModel):
    document: str
    page: int
    snippet: str


class AnswerOut(BaseModel):
    question: str
    answer: str
    found: bool
    confidence: float
    citations: List[Citation]


@app.get("/health")
def health():
    r = get_retriever()
    return {"status": "ok", "passages": len(r.passages), "documents": sorted({p.title for p in r.passages})}


@app.get("/ask", response_model=AnswerOut)
def ask(q: str = Query(..., min_length=3, max_length=300)):
    a = answer_question(get_retriever(), q)
    return AnswerOut(question=q, answer=a.answer, found=a.found, confidence=a.confidence,
                     citations=[Citation(**c.__dict__) for c in a.citations])
