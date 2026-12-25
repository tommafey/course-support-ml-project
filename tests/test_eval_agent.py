import json
import unittest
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
