"""Turn retrieved passages into a cited, extractive answer, or refuse."""
import re
from dataclasses import dataclass, field

from .retriever import Retriever, tokens

NOT_FOUND = "I couldn't find this in the documents."
MIN_COVERAGE = 0.65   # share of the question's weighted terms the best passage must contain
MIN_SCORE = 6.0       # minimum BM25 score of the best passage (BM25-only mode)
MIN_COSINE = 0.62     # minimum cosine similarity of the best passage (hybrid mode)
MIN_COVERAGE_DENSE = 0.35


@dataclass
class Citation:
    document: str
    page: int
    snippet: str


@dataclass
class Answer:
    answer: str
    found: bool
    citations: list = field(default_factory=list)
    confidence: float = 0.0


def best_sentences(passage_text, q_tokens, n=2):
    sents = re.split(r"(?<=[.!?])\s+", passage_text)
    qset = set(q_tokens)
    scored = [(len(qset & set(tokens(s))), -i, s) for i, s in enumerate(sents)]
    top = sorted(scored, reverse=True)[:n]
    return " ".join(s for _, _, s in sorted(top, key=lambda x: -x[1]) if s)


def answer_question(retriever: Retriever, question: str, k: int = 3) -> Answer:
    q_tokens, hits = retriever.search(question, k=k)
    if not hits:
        return Answer(NOT_FOUND, False)
    bm, cos, top = hits[0]
    cov = retriever.coverage(q_tokens, top)
    dense = retriever.dense is not None
    # Supported only if the passage is semantically close (dense) AND shares the question's key terms.
    supported = (cos >= MIN_COSINE and cov >= MIN_COVERAGE_DENSE) if dense else (bm >= MIN_SCORE and cov >= MIN_COVERAGE)
    if not supported:
        return Answer(NOT_FOUND, False, confidence=round(cos if dense else cov, 2))
    text = best_sentences(top.text, q_tokens)
    cites = [Citation(document=p.title, page=p.page, snippet=p.text[:600]) for _, _, p in hits[:3]]
    return Answer(text, True, cites, round(cos if dense else cov, 2))
