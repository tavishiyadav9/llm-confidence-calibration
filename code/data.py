"""Questions, Wikipedia passages and an overlap check."""
import re
import time

from config import LETTERS


def to_row(question, choices, answer):
    return {"question": question, **dict(zip(LETTERS, choices)), "answer": int(answer)}


def load_questions(settings):
    from datasets import load_dataset
    data = load_dataset(settings.dataset, settings.subset)
    test, train = ([to_row(r["question"], r["choices"], r["answer"]) for r in data[name]]
                   for name in ("test", "validation"))
    if (len(test), len(train)) != (settings.expected_test, settings.expected_train):
        raise ValueError(f"Unexpected dataset size: {len(test)} test, {len(train)} training")
    return train, test


def normalize(row):
    text = " ".join([row["question"], *(row[letter] for letter in LETTERS)])
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def overlap(train, test):
    """Training questions that also appear in the test set."""
    seen = {normalize(row) for row in test}
    return [i for i, row in enumerate(train) if normalize(row) in seen]


def split_passages(text, size, step_back):
    words = text.split()
    step = size - step_back
    starts = range(0, max(len(words) - step_back, 1), step)
    return [" ".join(words[i:i + size]) for i in starts if words[i:i + size]]


def fetch_article(topic, attempts=6):
    """One plain-text article. Waits and tries again when Wikipedia asks for a pause."""
    import requests
    for _ in range(attempts):
        reply = requests.get("https://en.wikipedia.org/w/api.php", timeout=60, headers={
            "User-Agent": "calibration-study/2.0"}, params={
            "action": "query", "prop": "extracts|revisions", "rvprop": "ids",
            "explaintext": 1, "redirects": 1, "titles": topic, "format": "json",
            "formatversion": 2})
        if reply.status_code != 429:
            break
        time.sleep(max(30, int(reply.headers.get("Retry-After", 0))))
    reply.raise_for_status()
    page = reply.json()["query"]["pages"][0]
    if page.get("missing") or len(page.get("extract", "").split()) < 200:
        raise ValueError(f"No usable article for {topic}")
    return page


def fetch_passages(settings):
    """Passages from every topic, with the revision used, so the run can be repeated."""
    passages, sources = [], []
    for topic in settings.topics:
        page = fetch_article(topic)
        found = split_passages(page["extract"], settings.passage_words, settings.passage_overlap)
        passages += found
        sources.append({"topic": topic, "title": page["title"], "passages": len(found),
                        "revision": page["revisions"][0]["revid"]})
        time.sleep(3)
    return passages, sources
