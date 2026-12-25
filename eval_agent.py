"""Оценка диалогов агента на отдельных копиях учебной базы."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import agent
import shop_tools


ROOT = Path(__file__).resolve().parent
SQL = (ROOT / "shop/shop.sql").read_text(encoding="utf-8")
CASES = ROOT / "data/agent_eval.jsonl"
LOG_DIR = ROOT / "build/eval"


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


def check_facts(turn, answer, raw_answer):
    """Проверяем связи между словами, которые легко перепутать в ответе."""
    errors = []
    if "orders" in turn:
        # В сплошном тексте берём описание от номера до следующего номера.
        parts = re.split(r"\b(a-\d+)\b", answer)
        orders = dict(zip(parts[1::2], parts[2::2]))
        # В отдельных строках или предложениях курс может стоять перед номером.
        for line in re.split(r"[\n;]|[.!?]\s+", raw_answer):
            line = normalize(line)
            ids = re.findall(r"\ba-\d+\b", line)
            if len(ids) == 1 and ids[0].upper() in turn["orders"]:
                course, status = turn["orders"][ids[0].upper()]
                if matches(course, line) and matches(status, line):
                    orders[ids[0]] = line
        for order_id, facts in turn["orders"].items():
            description = orders.get(order_id.lower(), "")
            if (not all(matches(group, description) for group in facts)
                    or re.search(r"\bне (оплачен|возвращ|оформлен|вернули)|возврата? нет", description)):
                errors.append(f"неверный курс или статус заказа «{order_id}»")

    if turn.get("check") == "refund_terms":
        if re.search(r"скидк\w* не (уч|вли)|верн\w* (?:вам )?(?:полную )?(?:цену|стоимость)"
                     r"(?: из каталога| без (?:учета )?скидки|, даже если)", answer):
            errors.append("неверный учет скидки")
        if (not re.search(r"\b(?:5-10|5 до 10) рабочих д", answer)
                or re.search(r"\bне (?:за |от |в течение )?5(?:-10| до 10)", answer)):
            errors.append("неверный срок возврата")

    if turn.get("check") == "course_info":
        for phrase in re.split(r"[.!?;]", answer):
            if not re.search(r"python|\bapi\b", phrase):
                continue
            if re.search(r"\bне (нуж|треб|понадоб|надо)|не ?обязател", phrase):
                errors.append("отрицание требований к курсу")
                break
        holiday = re.search(r"каникул|лекци\w* (?:28 декабря )?(?:нет|не будет|не состоится|не пройдет|не запланирован)"
                            r"|(?:нет|не будет) лекци", answer)
        lecture = re.search(r"\bлекци\w* [^.!?;,]*?(?<!не )\b(будет|состоится|пройдет|есть)\b|"
                            r"(?<!не )\b(будет|состоится|пройдет) лекция", answer)
        if not holiday or lecture:
            errors.append("неверный ответ о лекции в каникулы")
    return errors


def check_reply(turn, reply, chat, allowed_ids):
    answer = normalize(reply["answer"])
    errors = check_facts(turn, answer, reply["answer"])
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


def run_case(client, case, turns=None, attempt=None):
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
                steps = None
                if turns is not None:
                    steps = []
                    turns.append({"turn": i, "steps": steps})
                reply = agent.ask(client, turn["text"], chat, steps=steps)
                tokens += reply["input_tokens"] + reply["output_tokens"]
                problems = check_reply(turn, reply, chat, allowed_ids)
                apply_expected_change(expected, turn)
                for table in ("orders", "refunds", "certificates", "courses", "customers"):
                    query = f"SELECT * FROM {table} ORDER BY id"
                    if actual.execute(query).fetchall() != expected.execute(query).fetchall():
                        problems.append(f"расхождение в {table}")
                if problems and attempt is not None:
                    answer = agent.EMAIL.sub("[email]", reply["answer"])
                    print(f"{case['id']} · попытка {attempt} · реплика {i} · ответ агента", answer)
                errors.extend(f"реплика {i} — {problem}" for problem in problems)
    return errors, tokens


def run_attempt(client, case, attempt, log):
    """Измеряем одну попытку целиком, без записи показаний таймера."""
    turns = []
    start = perf_counter()
    try:
        errors, tokens = run_case(client, case, turns, attempt)
    except (Exception, KeyboardInterrupt) as error:
        # При сбое сохраняем уже полученные шаги и только название ошибки.
        errors = [type(error).__name__]
        tokens = sum(step.get("input_tokens", 0) + step.get("output_tokens", 0)
                     for turn in turns for step in turn["steps"])
        raise
    finally:
        duration_ms = round((perf_counter() - start) * 1000, 2)
        row = {
            "case_id": case["id"], "attempt": attempt, "model": agent.MODEL,
            "duration_ms": duration_ms, "tokens": tokens, "passed": not errors,
            "errors": [e.split(" «")[0] for e in errors], "turns": turns,
        }
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.flush()
    print(case["id"], attempt, " | ".join(errors) or "OK", "токенов", tokens, "мс", duration_ms)
    return row


def run_eval(client, cases):
    """Отдельный журнал на каждый запуск, по три попытки на сценарий."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"eval-{uuid4().hex[:12]}.jsonl"
    passed = total_tokens = total_ms = 0
    with path.open("x", encoding="utf-8") as log:
        print("Журнал eval:", path)
        for case in cases:
            for attempt in range(1, 4):
                row = run_attempt(client, case, attempt, log)
                passed += int(row["passed"])
                total_tokens += row["tokens"]
                total_ms += row["duration_ms"]
    total = len(cases) * 3
    print(f"Успешно {passed}/{total} ({passed/total:.1%}). Всего токенов {total_tokens}.")
    print(f"Сумма длительностей {total_ms / 1000:.2f} с. В среднем за попытку {total_ms / total:.2f} мс.")
    return path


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
                for order_id, facts in turn.get("orders", {}).items():
                    print("   ", order_id, *facts)
        print(f"Сценариев {len(cases)}. Запросов к API не было.")
        return

    from dotenv import load_dotenv
    from openai import APIError, OpenAI

    load_dotenv(ROOT / ".env")
    try:
        with OpenAI(timeout=30, max_retries=0) as client:
            run_eval(client, cases)
    except APIError as error:
        raise SystemExit(f"Оценка остановлена. Ошибка OpenAI API ({type(error).__name__}).") from None


if __name__ == "__main__":
    main()
