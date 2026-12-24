import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent / "build" / "shop.db"
TODAY = "2026-12-15"  # Фиксированная дата из shop/rules.md


@contextmanager
def _database(write=False):
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=" + mode, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            if write:
                # Проверяем заказ и меняем его в одной транзакции.
                db.execute("BEGIN IMMEDIATE")
            yield db


def _email(email):
    if not isinstance(email, str) or "@" not in email:
        raise ValueError("Укажите email покупателя.")
    return email.strip().lower()


def get_orders(email: str) -> list[dict]:
    """Возвращает заказы покупателя по его email."""
    email = _email(email)
    sql = """
        SELECT o.id, c.title, o.amount, o.status, o.progress_pct
        FROM customers AS u
        JOIN orders AS o ON o.customer_id = u.id
        JOIN courses AS c ON c.id = o.course_id
        WHERE u.email = ?
        ORDER BY o.id
    """

    with _database() as db:
        return [dict(row) for row in db.execute(sql, (email,))]


def _order(db, email, order_id):
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("Укажите номер заказа.")
    # Комментарии покупателей не нужны для проверки условий магазина.
    sql = """
        SELECT o.id, c.title, c.start_date, o.created_at, o.amount, o.status,
               o.progress_pct, r.created_at AS refunded_at, r.amount AS refund_amount,
               s.created_at AS certificate_date
        FROM orders AS o
        JOIN customers AS u ON u.id = o.customer_id
        JOIN courses AS c ON c.id = o.course_id
        LEFT JOIN refunds AS r ON r.order_id = o.id
        LEFT JOIN certificates AS s ON s.order_id = o.id
        WHERE u.email = ? AND o.id = ?
    """
    row = db.execute(sql, (_email(email), order_id.strip().upper())).fetchone()
    if row is None:
        raise ValueError("Заказ не найден для этого email.")
    return dict(row)


def get_order_details(email: str, order_id: str) -> dict:
    """Показывает один заказ, включая даты возврата и выдачи сертификата."""
    with _database() as db:
        return _order(db, email, order_id)


def _refund_terms(order):
    # Даты хранятся в формате ГГГГ-ММ-ДД, поэтому их можно сравнивать как строки.
    started = order["start_date"] <= TODAY
    if order["status"] == "refunded" or order["refunded_at"]:
        reason = "Возврат уже оформлен."
    elif order["status"] != "paid":
        reason = "Заказ отменён, оплаты нет."
    elif started and order["created_at"] < "2026-12-01":
        reason = "Курс уже начался, заказ оплачен до 1 декабря 2026 года."
    elif started and order["progress_pct"] >= 30:
        reason = "Курс уже начался и пройден на 30% или больше."
    else:
        reason = "Курс ещё не начался." if not started else "Дата оплаты и прогресс подходят."
        return {"allowed": True, "amount": order["amount"], "reason": reason}
    return {"allowed": False, "amount": 0, "reason": reason}


def check_refund(email: str, order_id: str) -> dict:
    """Проверяет возможность возврата без изменения заказа."""
    return _refund_terms(get_order_details(email, order_id))


def create_refund(
    email: str, order_id: str, *, confirmed: bool = False,
    reason: str = "По просьбе покупателя", expected_amount: int | None = None,
) -> dict:
    """После подтверждения возвращает ровно ту сумму, которую заплатил покупатель."""
    with _database(write=confirmed is True) as db:
        order = _order(db, email, order_id)
        terms = _refund_terms(order)
        if not terms["allowed"]:
            return {"status": "denied", "reason": terms["reason"]}

        result = {"order_id": order["id"], "amount": terms["amount"]}
        if confirmed is not True:
            return {"status": "confirmation_required", **result}
        if expected_amount is not None and terms["amount"] != expected_amount:
            return {"status": "denied", "reason": "Сумма изменилась. Запросите возврат заново."}

        db.execute(
            "INSERT INTO refunds (order_id, amount, created_at, reason) VALUES (?, ?, ?, ?)",
            (order["id"], terms["amount"], TODAY, reason),
        )
        db.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order["id"],))
        return {"status": "refunded", **result, "created_at": TODAY}


def create_certificate(email: str, order_id: str, *, confirmed: bool = False) -> dict:
    """Выдаёт один сертификат на оплаченный заказ с прогрессом от 80%."""
    with _database(write=confirmed is True) as db:
        order = _order(db, email, order_id)
        if order["certificate_date"]:
            return {
                "status": "already_issued",
                "order_id": order["id"],
                "created_at": order["certificate_date"],
            }
        if order["status"] != "paid":
            return {"status": "denied", "reason": "Сертификат доступен только по оплаченному заказу."}
        if order["progress_pct"] < 80:
            return {"status": "denied", "reason": "Для сертификата нужно пройти не менее 80% курса."}
        if confirmed is not True:
            return {"status": "confirmation_required", "order_id": order["id"]}

        db.execute(
            "INSERT INTO certificates (order_id, created_at) VALUES (?, ?)",
            (order["id"], TODAY),
        )
        return {"status": "issued", "order_id": order["id"], "created_at": TODAY}
