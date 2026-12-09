"""BM25 retrieval with an explicit "not supported by the documents" decision."""
import math
import re
from collections import Counter

STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being do does did
can could should would may might must will shall i me my we our you your it its this that these those there their
what which who whom whose when where why how about into than then so such not no any all some each per also have
has had get got tell please give list explain describe many much long often""".split())


BM25_WEIGHT, RRF_K = 3, 10   # keyword ranking counts 3x in the fusion (picked from a small grid, see README)


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ingly", "ings", "ing", "edly", "ied", "ies", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)] + ("y" if suf in ("ied", "ies") else "")
    return w


def tokens(text: str):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


class Retriever:
    def __init__(self, passages, k1=1.4, b=0.75, dense=None, embed_query=None):
        """dense: optional (n, d) matrix of normalised passage embeddings; embed_query: callable str -> vector."""
        self.passages = passages
        self.dense, self.embed_query = dense, embed_query
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(p.text)) for p in passages]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, q_tokens, i):
        d, dl, s = self.docs[i], self.len[i], 0.0
        for t in set(q_tokens):
            f = d.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return s

    def search(self, query: str, k: int = 3):
        """Return (query tokens, [(bm25, dense_cosine, passage)]) ranked by reciprocal-rank fusion."""
        q = tokens(query)
        n = len(self.passages)
        bm = [self.score(q, i) for i in range(n)] if q else [0.0] * n
        if self.dense is not None and self.embed_query is not None:
            cos = (self.dense @ self.embed_query(query)).tolist()
        else:
            cos = [0.0] * n
        def ranks(vals):
            order = sorted(range(n), key=lambda i: -vals[i])
            r = [0] * n
            for pos, i in enumerate(order):
                r[i] = pos
            return r
        rb, rc = ranks(bm), ranks(cos)
        use_dense = self.dense is not None
        fused = [BM25_WEIGHT / (RRF_K + rb[i]) + (1 / (RRF_K + rc[i]) if use_dense else 0) for i in range(n)]
        top = sorted(range(n), key=lambda i: -fused[i])[:k]
        return q, [(bm[i], cos[i], self.passages[i]) for i in top if bm[i] > 0 or cos[i] > 0]

    def coverage(self, q_tokens, passage):
        """Share of the question's idf weight found in the passage."""
        have = set(tokens(passage.text))
        total = sum(self.idf.get(t, 0) or 1.0 for t in set(q_tokens)) or 1.0
        got = sum(self.idf.get(t, 0) or 1.0 for t in set(q_tokens) if t in have)
        return got / total
