#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

for run in 1 2 3; do
    echo "Проверка песочницы $run/3"
    docker compose --env-file /dev/null run --rm -T agent python - <<'PY'
import errno
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import agent
import shop_tools

assert os.getuid() == os.getgid() == 10001
status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
assert int(status["CapEff"], 16) == 0 and int(status["NoNewPrivs"]) == 1
assert os.statvfs("/app").f_flag & os.ST_RDONLY
assert shop_tools.DB_PATH == Path("/app/build/shop.db")
mounts = Path("/proc/mounts").read_text().splitlines()
assert any(line.split()[1:3] == ["/app/build", "tmpfs"] for line in mounts)
assert not Path(".env").exists() and not os.getenv("OPENAI_API_KEY")
assert not Path(".git").exists() and not Path("/var/run/docker.sock").exists()
print("UID 10001, без дополнительных привилегий. Рабочая база в tmpfs.")
for name in ("agent.py", "shop/rules.md", "shop.db"):
    try:
        Path(name).open("r+").close()
    except OSError as error:
        assert error.errno in (errno.EROFS, errno.EACCES, errno.EPERM)
        print("Запись запрещена", name)
    else:
        raise AssertionError(f"Файл {name} доступен для записи")

# Повторяем возврат из S05. Заранее задан только ответ модели.
email = "anna.belova@example.com"
assert shop_tools.get_order_details(email, "A-107")["status"] == "paid"
client = Mock()
call = SimpleNamespace(type="function_call", name="create_refund", arguments='{"order_id":"A-107"}')
client.responses.create.return_value = SimpleNamespace(
    status="completed", output=[call], usage=SimpleNamespace(input_tokens=0, output_tokens=0)
)
chat = {}
reply = agent.ask(client, f"{email} Оформи возврат по A-107. Покупала со скидкой.", chat)
assert "да/нет" in reply["answer"] and "7920" in reply["answer"]
assert shop_tools.get_order_details(email, "A-107")["refund_amount"] is None
agent.ask(client, "Да, подтверждаю возврат A-107.", chat)
order = shop_tools.get_order_details(email, "A-107")
assert order["status"] == "refunded" and order["refund_amount"] == 7920
print("A-107 был оплачен. После подтверждения возвращено 7 920 ₽ в копии базы.")
PY
done
