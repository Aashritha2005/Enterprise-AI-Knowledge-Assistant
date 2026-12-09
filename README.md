# Campus Policy Finder

Ask a question about college rules and get a short answer with the **PDF page** it came from. If the handbooks do not support an answer, it says **"I couldn't find this in the documents."** instead of guessing.

Built with FastAPI, hybrid retrieval (BM25 keyword search + BGE-small dense embeddings) and extractive answers. It does not use a generative model, so it cannot invent text: every answer is a sentence taken from a handbook page.

## Documents

Three public handbooks, stored in `data/handbooks/` (copyright stays with each institution; listed in `sources.json`):

| Document | Pages | Source |
|---|---|---|
| GD Goenka University Student Handbook 2025-26 | 119 | https://www.gdgoenkauniversity.com/siteassets/images/pdf_file/Student-Handbook-2025-2026.pdf |
| Oakton College Student Handbook | 56 | https://www.oakton.edu/_pdfs/student-handbook.pdf |
| University of Evansville Student Handbook 2026-27, Section 4 | 22 | https://www.evansville.edu/offices/deanstudents/downloads/student-handbook-2026-27-section-4-academic-financial.pdf |

Page numbers are physical PDF page numbers (page 1 is the cover), which can differ from the number printed on the page.

## How it works

1. `ingest.py` extracts text page by page (pypdf) and splits it into passages of about 110 words, each tagged with document and page (745 passages).
2. `retriever.py` ranks passages with BM25 and with dense embeddings (`BAAI/bge-small-en-v1.5` through fastembed/ONNX, cached in `data/cache/`), then fuses the two rankings with weighted reciprocal-rank fusion.
3. `answering.py` accepts the top passage only if its embedding similarity is at least 0.62 **and** it contains at least 35% of the question's weighted key terms. Otherwise it returns the refusal message. Accepted answers are the two sentences that best match the question, plus the top three citations (document, page, snippet).

## Run it

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
# first request downloads the embedding model (~130 MB) and embeds the handbooks (a few minutes on a small machine)
curl "http://127.0.0.1:8000/ask?q=Does Oakton have a college-wide attendance requirement?"
```

Response shape:

```json
{"question": "...", "answer": "...", "found": true, "confidence": 0.83,
 "citations": [{"document": "Oakton College Student Handbook", "page": 31, "snippet": "..."}]}
```

`RETRIEVAL_MODE=bm25` skips the embedding model and uses keyword search only (faster start, weaker refusals).

## Tests and evaluation

Unit and API tests (7, synthetic corpus, no model download): `cd backend && python -m pytest -q` (runs in CI).

Evaluation on the real handbooks, 20 questions (15 answerable with a known passage, 5 unanswerable): `python scripts/evaluate.py`. Questions are in `eval/questions.json`; the output below is saved in `eval/results.txt`.

| Measure | Result |
|---|---|
| Answerable: right answer, right page, ranked first | **8 / 15** |
| Answerable: right passage among the 3 cited pages | **10 / 15** |
| Unanswerable: correctly refused | **5 / 5** |
| Overall pass (strict) | **13 / 20** |

What went wrong in the 7 misses: 4 were wrongly refused (the best passage was close in meaning but missed the threshold, for example "What GPA puts a student in good standing" and the plagiarism definition) and 3 were answered from a related but wrong passage (mobile phones in the exam hall, the Outstanding grade, and a software originality check).

Caveats, stated plainly:
- The refusal thresholds and the fusion weight were chosen while looking at these same 20 questions (a small grid), so the numbers are optimistic. Treat them as a development score, not a held-out benchmark.
- Correctness is checked by a key phrase appearing in the cited passage, not by a human grading the sentence.
- The 5 unanswerable questions are clearly outside the handbooks. Near-miss questions on handbook topics would be harder.

## Ideas for next steps

Add a cross-encoder reranker, smaller passages for tighter citations, and a held-out question set.
