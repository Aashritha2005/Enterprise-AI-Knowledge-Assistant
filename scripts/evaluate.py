"""Run the 20-question evaluation and print per-question results plus a summary."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.answering import answer_question  # noqa: E402
from app.corpus import load_corpus  # noqa: E402
from app.embeddings import embed_passages, embed_query  # noqa: E402
from app.retriever import Retriever  # noqa: E402


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


def main():
    passages = load_corpus(ROOT / "data" / "handbooks")
    dense = embed_passages([p.text for p in passages], ROOT / "data" / "cache", budget_s=60)
    retriever = Retriever(passages, dense=dense, embed_query=embed_query)
    if "--scores" in sys.argv:
        for item in json.loads((ROOT / "eval" / "questions.json").read_text()):
            q, hits = retriever.search(item["q"])
            b, c, p = hits[0]
            print("%.2f cov=%.2f bm=%.1f %s" % (c, retriever.coverage(q, p), b, item["q"][:60]))
        return 0
    titles = {"gdgu": "GD Goenka", "oakton": "Oakton", "evansville": "Evansville"}
    rows, ok = [], 0
    stats = dict(correct=0, wrong_or_missed=0, refused_ok=0, hallucinated=0)
    top3 = 0
    for item in json.loads((ROOT / "eval" / "questions.json").read_text()):
        a = answer_question(retriever, item["q"])
        answerable = item["phrase"] is not None
        if answerable:
            passed = (a.found and a.citations and titles[item["doc"]] in a.citations[0].document
                      and norm(item["phrase"]) in norm(a.answer + " " + a.citations[0].snippet))
            stats["correct" if passed else "wrong_or_missed"] += 1
            in3 = a.found and any(titles[item["doc"]] in c.document and norm(item["phrase"]) in norm(c.snippet) for c in a.citations)
            top3 += bool(in3)
        else:
            passed = not a.found
            stats["refused_ok" if passed else "hallucinated"] += 1
        cite = ("%s p.%d" % (a.citations[0].document.split(" Student")[0], a.citations[0].page)) if a.citations else "-"
        rows.append((len(rows) + 1, "PASS" if passed else "FAIL", "answerable" if answerable else "unanswerable",
                     "answered" if a.found else "refused", cite, item["q"]))
        ok += passed
    for r in rows:
        print("%2d %-4s %-12s %-8s %-28s %s" % r)
    n_ans = stats["correct"] + stats["wrong_or_missed"]
    n_un = stats["refused_ok"] + stats["hallucinated"]
    print("\nAnswerable: %d/%d correct answer with the right page cited" % (stats["correct"], n_ans))
    print("Answerable, right passage within the 3 cited pages: %d/%d" % (top3, n_ans))
    print("Unanswerable: %d/%d correctly refused" % (stats["refused_ok"], n_un))
    print("Overall: %d/%d" % (ok, len(rows)))
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
