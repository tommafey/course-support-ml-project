"""Диалог с покупателем и последовательные вызовы инструментов магазина."""

import json
import os
import re
import sqlite3
import sys

import shop_tools


MODEL = "gpt-6-luna"
MAX_TOOL_CALLS = 5
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

FUNCTIONS = {
    "get_orders": shop_tools.get_orders,
    "get_order_details": shop_tools.get_order_details,
    "check_refund": shop_tools.check_refund,
    "create_refund": shop_tools.create_refund,
    "create_certificate": shop_tools.create_certificate,
}


def describe_tool(name, description):
    # Email подставляет Python. Модель может передать только номер заказа.
    fields = {} if name == "get_orders" else {"order_id": {"type": "string"}}
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        },
    }


TOOLS = [
    describe_tool("get_orders", "Показать список заказов покупателя."),
    describe_tool("get_order_details", "Узнать статус, прогресс или детали одного заказа."),
    describe_tool("check_refund", "Проверить возможность и сумму возврата."),
    describe_tool("create_refund", "Подготовить возврат, когда покупатель просит его оформить."),
    describe_tool("create_certificate", "Проверить выдачу сертификата и подготовить его оформление."),
]

INSTRUCTIONS = """
Ты помогаешь покупателям онлайн-курсов. Отвечай кратко по-русски.
Email уже известен программе. Учитывай предыдущие сообщения, включая вопрос до email.
Бери номера только из сообщений покупателя или get_orders. Никогда не выдумывай данные.
Для ответа по заказам используй функции. Можно вызвать несколько функций по очереди.
Если указан только курс, найди его через get_orders и продолжи с нужным заказом.
Если покупатель не назвал заказ или курс, найди его заказы. Если подходит несколько,
уточни номер, не выбирай заказ сам. Для списка назови номер, курс и статус.
Для вопроса о возможности возврата используй check_refund. При просьбе оформить
возврат или выдать сертификат вызови create_refund или create_certificate.
Подтверждения обрабатывает программа. Не объявляй операцию выполненной сам.
Когда данных достаточно, ответь без повторных вызовов.
По посторонним вопросам отвечай «Напишите на support@example.com».
"""


def run_tool(call, email, known_ids):
    args = json.loads(call.arguments)
    if call.name not in FUNCTIONS:
        raise ValueError("Неизвестный инструмент.")
    expected = set() if call.name == "get_orders" else {"order_id"}
    if not isinstance(args, dict) or set(args) != expected:
        raise ValueError("Неверные параметры инструмента.")
    if "order_id" in args:
        if not isinstance(args["order_id"], str) or args["order_id"].upper() not in known_ids:
            raise ValueError("Уточните номер заказа.")
    return FUNCTIONS[call.name](email, **args)


def confirm(chat, text, result):
    """Только отдельный ответ покупателя может разрешить запись в SQLite."""
    name, data = chat.pop("pending")
    order_id = data["order_id"]
    reply = text.strip().lower().rstrip(".!")
    if reply in ("нет", "отмена") or reply.startswith("нет,"):
        return "Операция отменена."

    action = "возврат" if name == "create_refund" else "выдачу сертификата за"
    exact = f"подтверждаю {action} {order_id.lower()}"
    if reply not in ("да", "подтверждаю", "да, подтверждаю", exact, "да, " + exact):
        return "Операция не выполнена. Чтобы начать заново, повторите запрос."

    result["tools"].append(name)
    if name == "create_refund":
        saved = shop_tools.create_refund(
            chat["email"], order_id, confirmed=True, expected_amount=data["amount"]
        )
        if saved["status"] == "refunded":
            return f"Возврат по {order_id} оформлен на {saved['amount']} ₽. Срок зачисления 5–10 рабочих дней."
    else:
        saved = shop_tools.create_certificate(chat["email"], order_id, confirmed=True)
        if saved["status"] == "issued":
            return f"Сертификат по {order_id} выдан {saved['created_at']}."
        if saved["status"] == "already_issued":
            return f"Сертификат уже выдан {saved['created_at']}."
    return saved["reason"]


def order_ids(question, orders):
    """Разрешаем номер из вопроса или единственный подходящий заказ."""
    numbers = set(re.findall(r"\bA-\d+\b", question.upper()))
    if numbers:
        return numbers
    # Например, слово LLM одинаково в «LLM-инженерия» и «за LLM-инженерию».
    words = set(re.findall(r"\w{3,}", question.lower())) - {"для"}
    matches = {row["id"] for row in orders if words.intersection(re.findall(r"\w+", row["title"].lower()))}
    if matches:
        return matches if len(matches) == 1 else set()
    if len(orders) == 1:
        return {orders[0]["id"]}
    return None


def agent_loop(client, chat, messages, result):
    """GPT выбирает следующую функцию или возвращает готовый ответ."""
    question = messages[-1]["content"]
    # Если покупатель только что дослал email, учитываем его исходный вопрос.
    if "question_before_email" in chat:
        question = chat.pop("question_before_email") + " " + question
    selected = order_ids(question, chat.get("orders", []))
    if selected is not None:
        chat["selected"] = selected
    for step in range(MAX_TOOL_CALLS + 1):
        response = client.responses.create(
            model=MODEL, instructions=INSTRUCTIONS, input=messages, tools=TOOLS,
            parallel_tool_calls=False, reasoning={"effort": "none"},
            max_output_tokens=600, store=False,
        )
        result["input_tokens"] += response.usage.input_tokens
        result["output_tokens"] += response.usage.output_tokens
        calls = [item for item in response.output if item.type == "function_call"]
        if response.status != "completed" or len(calls) > 1:
            return "Не удалось обработать запрос. Уточните вопрос."
        if not calls:
            return response.output_text or "Уточните вопрос по заказу."
        if step == MAX_TOOL_CALLS:
            return "Не удалось решить задачу за отведённое число шагов. Уточните запрос."

        call = calls[0]
        data = run_tool(call, chat["email"], chat.get("selected", set()))
        result["tools"].append(call.name)
        if call.name == "get_orders":
            chat["orders"] = data
            chat["selected"] = order_ids(question, data) or set()
        elif data.get("status") == "confirmation_required":
            chat["pending"] = (call.name, data)
            if call.name == "create_refund":
                return f"Оформить возврат {data['amount']} ₽ по заказу {data['order_id']}? (да/нет)"
            return f"Выдать сертификат по заказу {data['order_id']}? (да/нет)"

        # Модель на следующем шаге видит вызов и его результат с тем же call_id.
        output = {
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps(data, ensure_ascii=False),
        }
        messages = messages + response.output + [output]


def ask(client, question, chat=None):
    """Один ход диалога. У каждого покупателя свой словарь chat."""
    if chat is None:
        chat = {}
    result = {"tools": [], "answer": "", "input_tokens": 0, "output_tokens": 0}
    emails = set(EMAIL.findall(question.lower()))
    if len(emails) > 1 or (emails and chat.get("email") and chat["email"] not in emails):
        chat.pop("pending", None)
        result["answer"] = "Для другого email начните новый диалог командой /new."
        return result
    if emails:
        chat["email"] = emails.pop()

    text = EMAIL.sub("[email]", question)
    history = chat.setdefault("history", [])
    user = {"role": "user", "content": text}
    try:
        if not chat.get("email"):
            chat["question_before_email"] = text
            answer = "Для поиска заказов укажите один email покупателя."
        elif "pending" in chat:
            answer = confirm(chat, text, result)
        elif text.strip().lower().rstrip(".!") in ("да", "подтверждаю", "нет", "да, подтверждаю"):
            answer = "Сейчас нет операции, которая ждёт подтверждения."
        else:
            answer = agent_loop(client, chat, history + [user], result)
    except ValueError as error:
        answer = str(error)
    history.extend([user, {"role": "assistant", "content": answer}])
    result["answer"] = answer
    return result


def chat_cli(client):
    chat = {}
    print("Введите вопрос. /new начинает новый диалог, /exit завершает программу.")
    while True:
        question = input("Покупатель: ").strip()
        if question.lower() in ("/exit", "выход"):
            return
        if question.lower() == "/new":
            chat.clear()
            print("Новый диалог.")
            continue
        if not question:
            continue
        result = ask(client, question, chat)
        print("Инструменты:", " → ".join(result["tools"]) or "без вызова")
        print("Ответ:", result["answer"])
        print("Токены на входе и выходе:", result["input_tokens"], result["output_tokens"])


if __name__ == "__main__":
    from dotenv import load_dotenv
    from openai import APIError, OpenAI

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("Добавьте OPENAI_API_KEY в .env")
    try:
        with OpenAI(timeout=30, max_retries=0) as client:
            if len(sys.argv) > 1:
                print(ask(client, sys.argv[1])["answer"])
            else:
                chat_cli(client)
    except (EOFError, KeyboardInterrupt):
        print()
    except APIError as error:
        raise SystemExit(f"Ошибка OpenAI API ({type(error).__name__})") from None
    except sqlite3.Error:
        raise SystemExit("Проверьте базу build/shop.db по инструкции в README.") from None
