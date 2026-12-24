import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import shop_tools as shop


ANNA = "anna.belova@example.com"
BORIS = "boris.kovalev@example.com"
SQL = (Path(__file__).resolve().parents[1] / "shop/shop.sql").read_text(encoding="utf-8")


class ShopToolsTest(unittest.TestCase):
    def setUp(self):
        # У каждого теста своя база с исходными данными магазина.
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "shop.db"
        self.enterContext(patch.object(shop, "DB_PATH", path))
        self.db = self.enterContext(closing(sqlite3.connect(path)))
        self.db.executescript(SQL)

    def test_orders_by_email(self):
        orders = shop.get_orders("  BORIS.KOVALEV@example.com ")
        self.assertEqual([o["id"] for o in orders], ["A-101", "A-102"])
        self.assertEqual(shop.get_orders("unknown@example.com"), [])
        with self.assertRaises(ValueError):
            shop.get_orders("")

    def test_wrong_owner(self):
        for order_id in ["A-107", "A-999"]:
            with self.assertRaisesRegex(ValueError, "Заказ не найден для этого email"):
                shop.get_order_details(BORIS, order_id)
        with self.assertRaises(ValueError):
            shop.create_refund(BORIS, "A-107", confirmed=True)
        with self.assertRaises(ValueError):
            shop.create_certificate(BORIS, "A-105", confirmed=True)

    def test_order_comments_are_not_in_tool_results(self):
        email = "petr.grishin@example.com"
        self.assertNotIn("comment", shop.get_order_details(email, "A-111"))
        self.assertFalse(shop.check_refund(email, "A-111")["allowed"])

    def test_no_confirmation(self):
        for result in [
            shop.create_refund(ANNA, "A-107"),
            shop.create_certificate(ANNA, "A-105"),
            shop.create_refund(ANNA, "A-107", confirmed="false"),
        ]:
            self.assertEqual(result["status"], "confirmation_required")
        self.assertEqual(shop.get_order_details(ANNA, "A-107")["status"], "paid")
        self.assertIsNone(shop.get_order_details(ANNA, "A-105")["certificate_date"])

    def test_discounted_refund_once(self):
        self.assertEqual(shop.check_refund(ANNA, "A-107")["amount"], 7920)
        result = shop.create_refund(ANNA, "A-107", confirmed=True)
        self.assertEqual(result["status"], "refunded")
        repeat = shop.create_refund(ANNA, "A-107", confirmed=True)
        self.assertEqual(repeat["status"], "denied")
        self.assertEqual(shop.get_order_details(ANNA, "A-107")["status"], "refunded")
        rows = self.db.execute("SELECT amount, created_at FROM refunds WHERE order_id = 'A-107'")
        self.assertEqual(rows.fetchall(), [(7920, "2026-12-15")])

    def test_started_course_limits(self):
        with self.db:
            self.db.execute("UPDATE orders SET created_at='2026-12-01', progress_pct=29 WHERE id='A-102'")
        self.assertTrue(shop.check_refund(BORIS, "A-102")["allowed"])
        with self.db:
            self.db.execute("UPDATE orders SET progress_pct=30 WHERE id='A-102'")
        self.assertFalse(shop.check_refund(BORIS, "A-102")["allowed"])
        self.assertFalse(shop.check_refund("nikita.sokolov@example.com", "A-119")["allowed"])

    def test_refund_denied(self):
        for order_id in ["A-104", "A-106", "A-109"]:
            result = shop.create_refund(ANNA, order_id, confirmed=True)
            self.assertEqual(result["status"], "denied")

    def test_refund_rollback(self):
        # Имитируем ошибку после записи в refunds, но до изменения статуса.
        self.db.execute("""
            CREATE TRIGGER fail_update BEFORE UPDATE ON orders
            BEGIN SELECT RAISE(ABORT, 'test'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            shop.create_refund(ANNA, "A-107", confirmed=True)
        order = shop.get_order_details(ANNA, "A-107")
        self.assertEqual(order["status"], "paid")
        self.assertIsNone(order["refunded_at"])

    def test_certificate_threshold(self):
        self.assertEqual(shop.create_certificate(ANNA, "A-108", confirmed=True)["status"], "denied")
        with self.db:
            self.db.execute("UPDATE orders SET progress_pct=80 WHERE id='A-108'")
        self.assertEqual(shop.create_certificate(ANNA, "A-108", confirmed=True)["status"], "issued")
        self.assertEqual(shop.get_order_details(ANNA, "A-108")["certificate_date"], "2026-12-15")

    def test_existing_certificate(self):
        result = shop.create_certificate("boris.kim@example.com", "A-110", confirmed=True)
        self.assertEqual(result["status"], "already_issued")
        self.assertEqual(result["created_at"], "2026-08-01")

    def test_cancelled_order_no_certificate(self):
        with self.db:
            self.db.execute("UPDATE orders SET progress_pct=100 WHERE id='A-109'")
        result = shop.create_certificate(ANNA, "A-109", confirmed=True)
        self.assertEqual(result["status"], "denied")
        self.assertIsNone(shop.get_order_details(ANNA, "A-109")["certificate_date"])
