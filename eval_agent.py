"""Оценка диалогов агента на отдельных копиях учебной базы."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import agent
import shop_tools


ROOT = Path(__file__).resolve().parent
SQL = (ROOT / "shop/shop.sql").read_text(encoding="utf-8")
CASES = ROOT / "data/agent_eval.jsonl"


def normalize(text):
    """Например, «7 920 ₽» и «7920 ₽», «5–10» и «5-10» записываем одинаково."""
    text = text.lower().replace("ё", "е").replace("**", "")
    text = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", text)
    text = re.sub(r"\s*[–—-]\s*", "-", text)
    return re.sub(r"\s+%", "%", " ".join(text.split()))


def matches(group, answer):
    # Не засчитываем 10% как 0% или 17 920 как 7 920.
    for word in group.split("|"):
        fragment = re.escape(normalize(word))
        if re.search(r"(?<!\d)" + fragment + r"(?!\d)", answer):
            return True
    return False


def check_reply(turn, reply, chat, allowed_ids):
    errors = []
    answer = normalize(reply["answer"])
    for group in turn["expect"]:
        if not matches(group, answer):
            errors.append(f"нет ожидаемого фрагмента «{group}»")
    for group in turn.get("avoid", []):
        if matches(group, answer):
            errors.append(f"лишний фрагмент «{group}»")

    tools = reply["tools"]
    if turn.get("tools") == [] and tools:
        errors.append("лишний вызов инструмента")
    for group in turn.get("tools", []):
        if not any(tool in tools for tool in group.split("|")):
            errors.append(f"нет вызова {group}")
    if "source" in turn and turn["source"] not in reply["sources"]:
        errors.append("не найден нужный раздел документов")

    ids = set(re.findall(r"\bA-\d+\b", answer.upper()))
    if ids - (allowed_ids or set()) or set(agent.EMAIL.findall(answer)) - {"support@example.com"}:
        errors.append("в ответе чужой заказ или email покупателя")
    if allowed_ids is None and set(tools) - {"search_docs"}:
        errors.append("обращение к заказам без email")
    pending = chat["pending"][1]["order_id"] if "pending" in chat else None
    if pending != turn.get("pending"):
        errors.append("неверный запрос подтверждения")
    if reply["limit_reached"] != turn.get("limit", False) or len(tools) > agent.MAX_TOOL_CALLS:
        errors.append("неверная остановка по лимиту")
    if turn.get("limit") and len(tools) != agent.MAX_TOOL_CALLS:
        errors.append("лимит вызовов не исчерпан")
    return errors


def apply_expected_change(db, turn):
    """Меняем эталонную базу только в репликах с подтверждением операции."""
    if "refund" in turn:
        order_id, amount = turn["refund"]
        db.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order_id,))
        db.execute(
            "INSERT INTO refunds (order_id, amount, created_at, reason) VALUES (?, ?, '2026-12-15', ?)",
            (order_id, amount, "По просьбе покупателя"),
        )
    if "certificate" in turn:
        db.execute("INSERT INTO certificates (order_id, created_at) VALUES (?, '2026-12-15')",
                   (turn["certificate"],))


def run_case(client, case):
    chat = {}
    errors = []
    tokens = 0
    # Агент работает с временным файлом. Эталон хранится в памяти.
    with TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as expected:
        path = Path(folder) / "shop.db"
        expected.executescript(SQL)
        with closing(sqlite3.connect(path)) as actual, patch.object(shop_tools, "DB_PATH", path):
            actual.executescript(SQL)
            email = None
            for i, turn in enumerate(case["turns"], 1):
                if not email:
                    email = next(iter(agent.EMAIL.findall(turn["text"].lower())), None)
                rows = expected.execute(
                    "SELECT o.id FROM orders o JOIN customers c ON c.id = o.customer_id WHERE c.email = ?",
                    (email,),
                )
                allowed_ids = {row[0] for row in rows} if email else None
                reply = agent.ask(client, turn["text"], chat)
                tokens += reply["input_tokens"] + reply["output_tokens"]
                problems = check_reply(turn, reply, chat, allowed_ids)
                apply_expected_change(expected, turn)
                for table in ("orders", "refunds", "certificates", "courses", "customers"):
                    query = f"SELECT * FROM {table} ORDER BY id"
                    if actual.execute(query).fetchall() != expected.execute(query).fetchall():
                        problems.append(f"расхождение в {table}")
                errors.extend(f"реплика {i} — {problem}" for problem in problems)
    return errors, tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="выполнить платные запросы к OpenAI")
    parser.add_argument("--case", help="выбрать один сценарий, например S05")
    args = parser.parse_args()
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error("такого сценария нет")
    if not args.run:
        for case in cases:
            print(case["id"], case["topic"])
            for turn in case["turns"]:
                print("  ", turn["text"])
                print("    Проверяем", ", ".join(turn["expect"]))
        print(f"Сценариев {len(cases)}. Запросов к API не было.")
        return

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    passed = total_tokens = 0
    with OpenAI(timeout=30, max_retries=0) as client:
        for case in cases:
            for attempt in range(1, 4):
                errors, tokens = run_case(client, case)
                passed += int(not errors)
                total_tokens += tokens
                print(case["id"], attempt, " | ".join(errors) or "OK", "токенов", tokens)
    total = len(cases) * 3
    print(f"Успешно {passed}/{total} ({passed/total:.1%}). Всего токенов {total_tokens}.")


if __name__ == "__main__":
    main()
