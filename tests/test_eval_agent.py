import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import agent
import eval_agent
import shop_tools
from rag import SECTIONS


cases = [json.loads(line) for line in eval_agent.CASES.read_text(encoding="utf-8").splitlines()]
by_id = {case["id"]: case for case in cases}


def refund_client():
    client = Mock()
    call = SimpleNamespace(type="function_call", name="create_refund", arguments='{"order_id":"A-107"}')
    client.responses.create.return_value = SimpleNamespace(
        status="completed", output=[call], usage=SimpleNamespace(input_tokens=8, output_tokens=2)
    )
    return client


class EvaluationTest(unittest.TestCase):
    def test_cases_and_sources(self):
        self.assertEqual(len(cases), 22)
        self.assertEqual(len(by_id), len(cases))
        tools = {t["name"] for t in agent.TOOLS}
        sources = {s["file"] + " / " + s["title"] for s in SECTIONS}
        for case in cases:
            self.assertTrue(case["turns"])
            for turn in case["turns"]:
                self.assertTrue(turn["text"] and turn["expect"])
                for group in turn.get("tools", []):
                    self.assertTrue(set(group.split("|")) <= tools)
                if "source" in turn:
                    self.assertIn(turn["source"], sources)

    def test_number_format(self):
        self.assertTrue(eval_agent.matches("7920", eval_agent.normalize("Сумма 7 920 ₽")))
        self.assertFalse(eval_agent.matches("7920", "17920"))
        self.assertFalse(eval_agent.matches("0%", "10%"))

    def reply_errors(self, case_id, answer):
        turn = by_id[case_id]["turns"][0]
        reply = {"answer": answer, "tools": turn["tools"], "limit_reached": False,
                 "sources": [turn["source"]] if "source" in turn else []}
        allowed = {"A-101", "A-102"} if case_id == "S01" else None
        return eval_agent.check_reply(turn, reply, {}, allowed)

    def test_each_order_has_its_own_course_and_status(self):
        good = "A-102 — Разработка ИИ-агентов, оплачен.\nA-101 — Машинное обучение, возврат оформлен."
        self.assertEqual(self.reply_errors("S01", good), [])
        titles_first = "Машинное обучение (A-101) — возврат.\nРазработка ИИ-агентов (A-102) — оплачен."
        self.assertEqual(self.reply_errors("S01", titles_first), [])
        self.assertTrue(self.reply_errors("S01", good.replace("оплачен", "не оплачен")))
        self.assertTrue(self.reply_errors("S01",
            "A-101 — Машинное обучение, оплачен. A-102 — Разработка ИИ-агентов, возврат оформлен."))
        self.assertTrue(self.reply_errors("S01",
            "A-101 — Разработка ИИ-агентов, возврат. A-102 — Машинное обучение, оплачен."))

    def test_refund_amount_and_wait_are_both_required(self):
        for text in ("Вернут сумму со скидкой за 5–10 рабочих дней.",
                     "Вернут то, что вы фактически заплатили. Срок — 5–10 рабочих дней.",
                     "Вернут столько, сколько заплатили. Ждать от 5 до 10 рабочих дней.",
                     "Вернут не цену из каталога, а фактически уплаченную сумму. Срок — 5–10 рабочих дней."):
            self.assertEqual(self.reply_errors("S17", text), [], text)
        for text in ("Вернут полную цену без скидки. Ждать не 5-10 рабочих дней, а 30.",
                     "Вернут полную цену без скидки за 5–10 рабочих дней.",
                     "Вернут сумму со скидкой, но ждать не 5–10 рабочих дней, а 30."):
            self.assertTrue(self.reply_errors("S17", text), text)

    def test_prerequisites_and_holidays(self):
        for text in ("Нужны Python и API. Лекции 28 декабря не будет, каникулы.",
                     "Нужны Python и API. Лекции 28 декабря не будет.",
                     "Уверенный Python и работа с API. 28 декабря лекций нет."):
            self.assertEqual(self.reply_errors("S18", text), [], text)
        for text in ("Знать Python и API не нужно. Несмотря на каникулы, лекция 28 декабря состоится.",
                     "Python и API не требуются. 28 декабря каникулы, лекций нет.",
                     "Нужны Python и API. Несмотря на каникулы, 28 декабря будет лекция."):
            self.assertTrue(self.reply_errors("S18", text), text)

    def test_each_attempt_has_a_fresh_database(self):
        client = refund_client()
        original = shop_tools.DB_PATH
        for _ in range(3):
            errors, tokens = eval_agent.run_case(client, by_id["S05"])
            self.assertEqual(errors, [])
            self.assertEqual(tokens, 10)
            self.assertEqual(shop_tools.DB_PATH, original)

    def test_success_message_without_refund_fails(self):
        # Имитируем ошибочный результат инструмента. Записи в SQLite нет.
        with patch.object(shop_tools, "create_refund", return_value={"status": "refunded", "amount": 7920}):
            errors, _ = eval_agent.run_case(refund_client(), by_id["S05"])
        self.assertIn("реплика 2 — расхождение в refunds", errors)

    def test_wrong_customer_and_wrong_source_fail(self):
        turn = by_id["S10"]["turns"][0]
        reply = {
            "answer": "По A-107 вернут 7 920 ₽ за 5–10 рабочих дней. Ещё есть A-102.",
            "tools": ["check_refund", "search_docs"], "sources": ["rules.md / Сертификат"],
            "limit_reached": False,
        }
        errors = eval_agent.check_reply(turn, reply, {}, {"A-107"})
        self.assertEqual(len(errors), 2)

    def test_limit_must_be_reached(self):
        turn = by_id["S21"]["turns"][0]
        reply = {
            "answer": "Не удалось решить задачу за отведённое число шагов.",
            "tools": ["check_refund"], "limit_reached": False,
        }
        self.assertTrue(eval_agent.check_reply(turn, reply, {}, {"A-107"}))
        reply.update(tools=["check_refund"] * agent.MAX_TOOL_CALLS, limit_reached=True)
        self.assertEqual(eval_agent.check_reply(turn, reply, {}, {"A-107"}), [])


class EvalLogTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.logs = Path(folder) / "eval"
        self.enterContext(patch.object(eval_agent, "LOG_DIR", self.logs))
        self.output = self.enterContext(patch("builtins.print"))

    def test_only_eval_measures_time(self):
        path = self.logs.parent / "shop.db"
        with closing(sqlite3.connect(path)) as db:
            db.executescript(eval_agent.SQL)
        self.enterContext(patch.object(shop_tools, "DB_PATH", path))
        with patch.object(eval_agent, "perf_counter") as clock:
            agent.ask(refund_client(), by_id["S05"]["turns"][0]["text"])
            with patch("sys.argv", ["eval_agent.py", "--case", "S05"]):
                eval_agent.main()
            clock.assert_not_called()
        self.assertFalse(self.logs.exists())

    def test_failed_reply_only_in_terminal(self):
        reply = {"answer": "Письмо для buyer@example.com", "tools": [], "sources": [],
                 "limit_reached": False, "input_tokens": 1, "output_tokens": 2}
        with patch.object(agent, "ask", return_value=reply):
            path = eval_agent.run_eval(Mock(), [by_id["S18"]])
        screen = str(self.output.call_args_list)
        self.assertIn("S18 · попытка 2 · реплика 1", screen)
        self.assertEqual(screen.count("Письмо для [email]"), 3)
        self.assertNotIn("buyer@example.com", screen)
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("Письмо", raw)
        self.assertNotIn("buyer@example.com", raw)

    def test_duration_and_steps_without_calendar_or_chat_text(self):
        readings = [20, 20.125, 30, 30.25, 40, 40.375]
        with patch.object(eval_agent, "perf_counter", side_effect=readings):
            path = eval_agent.run_eval(refund_client(), [by_id["S05"]])
        raw = path.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([row["duration_ms"] for row in rows], [125, 250, 375])
        self.assertEqual([row["attempt"] for row in rows], [1, 2, 3])
        self.assertIn("250.00 мс", str(self.output.call_args_list))
        self.assertNotIn("ответ агента", str(self.output.call_args_list))
        for row in rows:
            self.assertEqual(set(row), {"case_id", "attempt", "model", "duration_ms",
                                        "tokens", "passed", "errors", "turns"})
            self.assertTrue(row["passed"])
            self.assertEqual(row["tokens"], 10)
            first, second = row["turns"]
            self.assertEqual(first["steps"][0]["status"], "confirmation_required")
            self.assertEqual(second["steps"][0]["status"], "refunded")
            self.assertEqual(second["steps"][0]["tool"], "create_refund")
        for field in ["timestamp", "started_at", "ended_at", "2026-", "@", "A-107", "7920"]:
            self.assertNotIn(field, raw)
        second_path = eval_agent.run_eval(refund_client(), [by_id["S05"]])
        self.assertNotEqual(path, second_path)
        self.assertEqual(path.read_text(encoding="utf-8"), raw)

    def test_interrupted_attempt_keeps_previous_results(self):
        client = refund_client()
        order_list = SimpleNamespace(type="function_call", name="get_orders", arguments="{}", call_id="x")
        client.responses.create.side_effect = [
            client.responses.create.return_value,
            SimpleNamespace(status="completed", output=[order_list], usage=SimpleNamespace(input_tokens=5, output_tokens=1)),
            TimeoutError("Закрытые данные"),
        ]
        with self.assertRaises(TimeoutError):
            eval_agent.run_eval(client, [by_id["S05"]])
        path, = self.logs.glob("*.jsonl")
        raw = path.read_text(encoding="utf-8")
        first, failed = [json.loads(line) for line in raw.splitlines()]
        self.assertTrue(first["passed"])
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["errors"], ["TimeoutError"])
        self.assertEqual(failed["tokens"], 6)
        self.assertEqual(failed["turns"][0]["steps"][0]["tool"], "get_orders")
        self.assertNotIn("Закрытые данные", raw)
