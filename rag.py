"""Поиск по разделам правил магазина и описаниям курсов."""

import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SHOP = Path(__file__).resolve().parent / "shop"
STOP_WORDS = set("кто как какая какие какой что где когда сколько сегодня нужно можно для мне курс курса курсе".split())
MIN_SCORE = 0.12
SECTIONS = []
for filename in ("courses.md", "rules.md"):
    document = (SHOP / filename).read_text(encoding="utf-8")
    intro, *sections = document.split("\n## ")
    for section in sections:
        title, body = section.split("\n", 1)
        if title == "Возврат":
            # В начале rules.md указаны текущая дата и дата оплаты.
            body = intro.split("\n", 1)[1].strip() + "\n" + body
        SECTIONS.append({"file": filename, "title": title, "text": body.strip()})

# Части слов помогают сопоставить разные окончания, например «агенты» и «агентов».
texts = [f"{s['title']} {s['text']}" for s in SECTIONS]
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
matrix = vectorizer.fit_transform(texts)


def search_docs(query: str) -> list[dict]:
    """Возвращает до двух похожих разделов вместе с их источниками."""
    words = set(re.findall(r"\w{3,}", query.lower())) - STOP_WORDS
    if not words:
        return []
    vector = vectorizer.transform([" ".join(sorted(words))])
    scores = cosine_similarity(vector, matrix)[0]
    # Точное совпадение с заголовком особенно важно для коротких названий Git и SQL.
    for i, section in enumerate(SECTIONS):
        if words.intersection(re.findall(r"\w+", section["title"].lower())):
            scores[i] += 0.15
    best = scores.argsort()[::-1][:2]
    # Оставляем второй раздел для составного вопроса, если он достаточно близок.
    threshold = max(MIN_SCORE, scores.max() / 3)
    return [SECTIONS[i] for i in best if scores[i] >= threshold]
