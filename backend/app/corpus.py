import json
from pathlib import Path

from .ingest import load_pdf


def load_corpus(root: Path):
    """Load every PDF listed in sources.json (doc id, title, file)."""
    sources = json.loads((root / "sources.json").read_text())
    passages = []
    for s in sources:
        passages.extend(load_pdf(root / s["file"], s["id"], s["title"]))
    return passages
