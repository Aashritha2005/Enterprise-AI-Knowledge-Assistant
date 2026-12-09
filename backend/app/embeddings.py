"""Dense embeddings (BAAI/bge-small-en-v1.5 via fastembed/ONNX) with an on-disk cache."""
import hashlib
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_model = None


def _get_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(MODEL)
    return _model


def embed_passages(texts, cache_dir: Path = None, budget_s: float = None):
    """Embed passages in batches, caching each batch so an interrupted run resumes where it stopped."""
    import time
    start, out, batch = time.time(), [], 16
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        key = hashlib.sha1(("|".join(chunk) + MODEL).encode()).hexdigest()[:16]
        path = (cache_dir / f"emb_{key}.npy") if cache_dir else None
        if path and path.exists():
            out.append(np.load(path)); continue
        if budget_s and time.time() - start > budget_s:
            raise TimeoutError("embedding budget used; re-run to resume (%d/%d done)" % (i, len(texts)))
        vecs = np.array(list(_get_model().embed([t[:1800] for t in chunk], batch_size=batch)), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        if path:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        out.append(vecs)
    return np.vstack(out)


def embed_query(q: str):
    v = np.array(list(_get_model().embed([QUERY_PREFIX + q]))[0], dtype=np.float32)
    return v / np.linalg.norm(v)
