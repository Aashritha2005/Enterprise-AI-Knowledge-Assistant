"""Read handbook PDFs into page-tagged passages."""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

TARGET_WORDS = 110   # passage size
MIN_WORDS = 20


@dataclass
class Passage:
    doc: str     # document id, e.g. "oakton"
    title: str   # human-readable title
    page: int    # 1-based PDF page number
    text: str


def clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return text


def split_page(text: str):
    """Split a page into passages of roughly TARGET_WORDS words, on paragraph / sentence edges."""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", clean(text))]
    sentences = []
    for p in paras:
        if p:
            sentences.extend(s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", p) if s)
    out, cur, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and count + w > TARGET_WORDS:
            out.append(" ".join(cur)); cur, count = [], 0
        cur.append(s); count += w
    if cur:
        out.append(" ".join(cur))
    return [p for p in out if len(p.split()) >= MIN_WORDS]


def load_pdf(path: Path, doc: str, title: str):
    reader = PdfReader(str(path))
    passages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # a damaged page should not stop ingestion
            continue
        for chunk in split_page(text):
            passages.append(Passage(doc=doc, title=title, page=i, text=chunk))
    return passages
