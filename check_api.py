"""Проверка доступа к модели одним коротким запросом."""

import os

from dotenv import load_dotenv
from openai import APIError, OpenAI

load_dotenv()
if not os.getenv("OPENAI_API_KEY", "").strip():
    raise SystemExit("Добавьте OPENAI_API_KEY в локальный файл .env")

try:
    client = OpenAI(timeout=20, max_retries=0)
    response = client.responses.create(
        model="gpt-6-luna",
        input="Ответь одним словом по-русски: Готово",
        reasoning={"effort": "none"},
        max_output_tokens=32,
        store=False,
    )
except APIError as error:
    status = getattr(error, "status_code", None)
    raise SystemExit(f"Запрос не прошёл. {type(error).__name__}, HTTP {status or 'нет ответа'}") from None

if response.status != "completed" or not response.output_text.strip():
    raise SystemExit("Модель не вернула полный текстовый ответ.")

print("Модель", response.model)
print("Ответ", response.output_text.strip())
print("Токены на входе и выходе", response.usage.input_tokens, response.usage.output_tokens)
