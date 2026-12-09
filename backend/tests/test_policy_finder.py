"""Fast tests with a tiny synthetic corpus (BM25 mode, no model download)."""
from fastapi.testclient import TestClient

from app import main
from app.answering import NOT_FOUND, answer_question
from app.ingest import Passage, split_page
from app.retriever import Retriever, tokens

PASSAGES = [
    Passage("a", "Demo College Handbook", 4,
            "Attendance policy. Students must attend at least 75% of the classes held in each course to be "
            "eligible for the end semester examination. Students below this limit are detained from the exam."),
    Passage("a", "Demo College Handbook", 9,
            "Library rules. Books are issued only on presenting a valid ID card. A late fee of two rupees per day "
            "applies to overdue books and the borrowing limit is three books at a time."),
    Passage("a", "Demo College Handbook", 12,
            "Hostel rules. Residents must return to the hostel before ten in the evening and visitors are not "
            "allowed in the rooms. Ragging is strictly prohibited and punishable by expulsion."),
]

# Filler pages so term statistics resemble a real corpus (BM25 thresholds assume hundreds of passages).
TOPICS = ["canteen menu", "sports ground booking", "parking permits", "alumni events", "lab safety",
          "transport routes", "scholarship forms", "convocation dates", "counselling services", "club activities"]
FILLER = [Passage("a", "Demo College Handbook", 20 + i,
                  "%s notice number %d. Details about %s are published by the office each term and students "
                  "should read the circular carefully before applying or planning anything for the semester."
                  % (TOPICS[i % 10].capitalize(), i, TOPICS[i % 10])) for i in range(60)]
CORPUS = PASSAGES + FILLER


def make_client():
    main._state["r"] = Retriever(CORPUS)
    return TestClient(main.app)


def test_tokens_drop_stopwords_and_stem():
    assert tokens("What are the attendance requirements?") == ["attendance", "requirement"]


def test_split_page_keeps_paragraphs_together_and_drops_tiny_fragments():
    text = "Header\n\n" + " ".join(["Sentence number %d is here with words." % i for i in range(30)])
    chunks = split_page(text)
    assert chunks and all(len(c.split()) >= 20 for c in chunks)


def test_answer_cites_the_right_page():
    a = answer_question(Retriever(CORPUS), "What attendance do I need to sit the semester exam?")
    assert a.found and a.citations[0].page == 4
    assert "75%" in a.answer


def test_unsupported_question_is_refused():
    a = answer_question(Retriever(CORPUS), "What is the stipend for a Google internship?")
    assert not a.found and a.answer == NOT_FOUND and a.citations == []


def test_api_ask_returns_page_reference():
    r = make_client().get("/ask", params={"q": "What is the late fee for overdue library books?"})
    body = r.json()
    assert r.status_code == 200 and body["found"] is True
    assert body["citations"][0]["page"] == 9
    assert body["citations"][0]["document"] == "Demo College Handbook"


def test_api_says_not_found_for_unanswerable():
    r = make_client().get("/ask", params={"q": "Who won the football championship in Brazil?"})
    assert r.json()["answer"] == "I couldn't find this in the documents."
    assert r.json()["found"] is False


def test_api_validates_input():
    c = make_client()
    assert c.get("/ask").status_code == 422
    assert c.get("/ask", params={"q": "hi"}).status_code == 422
    assert c.get("/ask", params={"q": "x" * 301}).status_code == 422
