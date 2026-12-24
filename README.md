# Разработка ИИ-агентов. Поддержка покупателей онлайн-курсов

Ветка `ai-agent` содержит проект по ИИ-агентам. [Проект по жизненному циклу ML](https://github.com/tommafey/course-support-ml-project/tree/v1.0) доступен по тегу `v1.0`.

## Проверка подключения к OpenAI

В корне проекта создайте окружение и установите зависимости для агента.

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements-agent.txt
```

Создайте в корне локальный файл `.env` со строкой `OPENAI_API_KEY=ваш_ключ`. Git игнорирует этот файл. Оставьте `.env.example` без ключа.

Команда `.venv/bin/python check_api.py` отправляет один короткий платный запрос в GPT-6 Luna и показывает ответ и расход токенов.

## База магазина

В [shop](shop/) лежат исходные данные, правила и описания курсов. По условию магазина сегодня 15 декабря 2026 года. Чтобы создать локальную базу при первом запуске, выполните из корня проекта

```bash
mkdir -p build
sqlite3 -bail build/shop.db < shop/shop.sql
```

В [shop_tools.py](shop_tools.py) функция `get_orders` находит заказы по email. Для остальных действий нужны и email, и номер заказа. `get_order_details` показывает детали, а `check_refund` проверяет возможность возврата и рассчитывает сумму с учётом скидки.

`create_refund` и `create_certificate` изменяют базу только при явном `confirmed=True`. До подтверждения для доступной операции они возвращают `confirmation_required`. Заказ и условия проверяются повторно при записи.

Пример проверки возврата без изменения базы

```bash
.venv/bin/python -c "from shop_tools import check_refund; print(check_refund('anna.belova@example.com', 'A-107'))"
```

Тесты используют временные базы и работают без ключа OpenAI на Python 3.11.

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_shop_tools.py' -v
```

---

## Жизненный цикл ML. Классификация обращений покупателей онлайн-курсов

Сервис помогает оператору поддержки направить сообщение в нужную очередь. Например, на вопрос «Как вернуть оплату за курс?» он отвечает `refund`. Другие категории обозначают сертификат (`certificate`), состояние заказа (`order_status`), информацию о курсе (`course_info`) и прочие вопросы (`other`). Сервис только выбирает категорию.

Это вариант В по заданию ЖЦ. В [pipeline.py](pipeline.py) TF-IDF переводит текст в числа, а логистическая регрессия выбирает класс. [FastAPI](app.py) загружает модель, которая прошла проверку качества. Все вычисления идут на CPU, без API-ключей.

Сравниваю модель на целых словах и модель на фрагментах слов. Основную метрику accuracy считаю по 18 вопросам. Macro-F1 можно посчитать по сохранённым предсказаниям из MLflow. Отдельно проверяю два некорректных входа. Метрику и порог выпуска описал в [протоколе](protocol.md).

| Версия | Признаки | Верно из 18 | Accuracy | Macro-F1 | Отклонено из 2 | Выпуск |
|---|---|---:|---:|---:|---:|---|
| baseline | Целые слова | 16 | 88,9% | 0,893 | 2 | Разрешён |
| candidate | Части слов длиной 3–5 символов | 17 | 94,4% | 0,949 | 2 | Выбран |
| control | Всегда один класс | 4 | 22,2% | 0,073 | 2 | Заблокирован |

[Ответы по примерам](artifacts/predictions.csv) · [Паспорт проекта](project_passport.md) · [Выгрузки и снимки экрана](artifacts/)

**Ограничения.** Данные учебные. Набор небольшой, поэтому оценка на реальных обращениях может отличаться.

## Установка

Нужны Python 3.11, uv, Git, для контейнера Docker. Команды ниже предназначены для macOS или Linux. Интернет нужен при установке и сборке образа. Данные уже в репозитории. Команды выполняются из корня проекта. Чтобы MLflow записал версию кода, перед обучением нужно зафиксировать исходники в Git.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
export MLFLOW_DISABLE_TELEMETRY=true
```

## Обучение baseline

```bash
python pipeline.py all baseline
```

Команда проверяет данные, обучает модель на целых словах и оценивает её. Для выпуска требуется accuracy не ниже 0,80 и отказ на обоих некорректных входах. После проверки модель регистрируется в MLflow и сохраняется в `build/releases/baseline.joblib`.

## Проверка candidate через Airflow

[Граф задач](dags/support.py) выполняет четыре шага по порядку. Сначала `prepare` проверяет данные, затем `evaluate` обучает и оценивает модель, `validate` проверяет порог, а `publish` сохраняет выпуск.

Для Airflow нужно отдельное окружение. Основное окружение `.venv` остаётся активным. При переходе в новый терминал нужно заново задать переменные `AIRFLOW_*`.

```bash
uv venv --python 3.11 .venv-airflow
uv pip install --python .venv-airflow/bin/python -r requirements-airflow.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/airflow dags test course_support
```

Следующий запуск намеренно заканчивается ошибкой на `validate`. Проверить в выводе сообщение `BLOCKED`. Шаг `publish` не должен выполниться.

```bash
.venv-airflow/bin/airflow dags test course_support -c '{"version":"control"}'
```

Проверить, что в `build/releases/` остались только baseline и candidate. Затем повторить запуск candidate и выполнить тесты.

```bash
.venv-airflow/bin/airflow dags test course_support
python -m pytest -q
```

Запуски можно посмотреть в интерфейсе Airflow. Команда задаёт `PATH` только для себя, чтобы `python` в терминале остался из `.venv`. Интерфейс откроется на http://localhost:8080, логин `admin`, пароль печатается в начале вывода. Остановить можно сочетанием Ctrl+C.

```bash
PATH="$PWD/.venv-airflow/bin:$PATH" .venv-airflow/bin/airflow standalone
```

## MLflow

В чистой базе получатся четыре запуска и три версии в Registry. Сравнить `predictions.json` у двух запусков candidate. При одинаковых входных данных ответы должны совпасть, а идентификаторы запусков будут разными.

Для просмотра эксперимента `course-support` и зарегистрированных версий в Models выполнить команду в активном окружении проекта. Открыть [MLflow](http://127.0.0.1:5001), после просмотра нажать Ctrl+C.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

После обучения команда `python -m pytest -q tests/test_artifacts.py` проверяет, что хеши кода, обучающих данных и проверочного набора совпадают с тегами запусков в локальной базе MLflow.

## Проверка API

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-access-log
```

В другом терминале выполнить три запроса. Схемы доступны на [странице API](http://127.0.0.1:8000/docs).

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -i http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"Как вернуть оплату за курс?"}'
```

Ожидаются статус `ok`, сведения о версии и ответ вида `{"label":"refund","version":"candidate-v3"}`. Номер версии зависит от числа выпусков в базе. Заголовок `X-Request-ID` связывает ответ с записью в журнале. Запрос из пробелов возвращает HTTP 422. Остановить сервер можно сочетанием Ctrl+C.

## Docker и откат

Перед сборкой запустить Docker и убедиться, что в `build/releases/` есть обе модели. Образ включает API и два проверенных файла модели. После изменения модели образ нужно пересобрать.

```bash
docker build -t course-support-ml:v1.0 .
docker run --rm -d --name course-support -p 127.0.0.1:8000:8000 course-support-ml:v1.0
docker logs course-support
```

После старта повторить три запроса из раздела выше. Проверить журнал через `docker logs course-support`. Для отката остановить контейнер и в том же образе выбрать baseline.

```bash
docker stop course-support
docker run --rm -d --name course-support -p 127.0.0.1:8000:8000 -e MODEL_PATH=build/releases/baseline.joblib course-support-ml:v1.0
```

Повторить запросы. Убедиться, что версия теперь начинается с `baseline`, а ответ на вопрос о возврате по-прежнему `refund`. Остановить контейнер командой `docker stop course-support`. Для возврата к выбранному выпуску снова запустить контейнер без `-e`.

## CI и частые проблемы

[GitHub Actions](.github/workflows/ci.yml) запускается при push в main и при pull request. Проверяются порог на реальном обучении candidate, тесты API и сборка образа. Для быстрой локальной проверки без Airflow можно выполнить `python pipeline.py all candidate`, затем `python -m pytest -q`.

* Если нет файла модели, выполнить `python pipeline.py all candidate` до старта API.
* Если контейнер сразу останавливается, повторить команду `docker run` без флага `-d`, чтобы увидеть ошибку в терминале. При ошибке доступа к `/app/app.py` или `/app/inputs.py` выполнить `chmod 644 app.py inputs.py` и пересобрать образ.
* Если Airflow не видит DAG, проверить текущую папку и три переменные выше. Для Airflow нужен исполняемый файл из `.venv-airflow`.
* Если порт 8000 занят, сначала остановить предыдущий сервер или контейнер. Если Docker недоступен, запустить Docker Desktop.
* Run ID и номера Registry создаются заново в каждом клоне. Сравнивать версии удобно в интерфейсе MLflow.
