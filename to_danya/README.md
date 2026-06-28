# AI-ассистент цифровой трансформации

Веб-сервис: пользователь вводит ИНН компании и опционально идею проекта. Сервис извлекает контекст из локального RAG-хранилища и формирует рекомендации через OpenAI-compatible LLM.

## Что реализовано

- Режим 1: только ИНН → 3–5 болей компании и 1–3 проекта цифровой трансформации.
- Режим 2: ИНН + идея проекта → строгая оценка идеи с актуальностью, pain mapping, реалистичностью, рисками, зависимостями, планом внедрения, метриками и итоговым решением.
- База знаний на 7 реальных компаниях с реальными ИНН.
- Локальный TF-IDF vector store без внешних embedding API.
- OpenAI-compatible Chat Completions клиент; ключ берется из `.env`.
- FastAPI backend и минимальная HTML-страница.
- `seed.py` для загрузки базы знаний.
- Docker Compose для полного старта.
- Тесты RAG, сервисного слоя и API.

## Архитектура

Ключевое решение: ИНН обрабатывается как строгий идентификатор, а не как обычный семантический запрос.

Пайплайн:

1. `POST /api/analyze` принимает `inn` и опциональный `project_idea`.
2. `AnalysisService` валидирует ИНН.
3. `CompanyRetriever` сначала делает точное извлечение компании по ИНН.
4. Затем retriever добавляет похожий контекст через TF-IDF vector search по описанию найденной компании.
5. В prompt передается только RAG-контекст.
6. Если `project_idea` не передана, запускается режим 1.
7. Если `project_idea` передана, запускается режим 2 с отдельной структурой строгой оценки идеи.

Почему так:

- точное совпадение по ИНН предотвращает ошибку “похожая компания вместо нужной”;
- похожие документы остаются полезны как дополнительный отраслевой контекст;
- TF-IDF достаточен для базы 5–7 документов и полностью воспроизводим в тестах;
- LLM-клиент вынесен за интерфейс, поэтому в тестах используется deterministic `mock`, а в runtime — OpenAI.

Основные модули:

- `app/rag/loader.py` — загрузка JSON-базы компаний;
- `app/rag/vector_store.py` — локальное TF-IDF vector store с сохранением в JSON;
- `app/rag/retriever.py` — точный поиск по ИНН + похожий RAG-контекст;
- `app/services/analysis.py` — orchestration режима 1 и режима 2;
- `app/llm/openai_client.py` — OpenAI-compatible Chat Completions клиент;
- `app/llm/fallback.py` — deterministic mock-LLM для тестов и демо без внешнего API;
- `app/main.py` — FastAPI приложение.

## Быстрый старт через Docker

```bash
cp .env.example .env
```

В `.env` замените `OPENAI_API_KEY=replace_me` на реальный ключ:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_real_openai_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

Затем:

```bash
docker-compose up --build
```

Сервис будет доступен:

- UI: <http://localhost:8000/>
- API docs: <http://localhost:8000/docs>
- healthcheck: <http://localhost:8000/health>

Для локального демо без внешнего API можно поставить:

```env
LLM_PROVIDER=mock
```

## Локальный запуск без Docker

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python seed.py
uvicorn app.main:app --reload
```

Если запускаете без OpenAI-ключа, установите `LLM_PROVIDER=mock` в `.env`.

## Загрузка базы знаний

База лежит в `app/data/companies.json` и содержит 7 реальных компаний.

```bash
python seed.py
```

Переопределить пути можно через аргументы:

```bash
python seed.py --data app/data/companies.json --out app/data/vector_store.json
```

Или через `.env`:

```env
KNOWLEDGE_BASE_PATH=app/data/companies.json
VECTOR_STORE_PATH=app/data/vector_store.json
RAG_TOP_K=3
```

## Пример API-запроса

Режим 1:

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"inn":"7707083893"}'
```

Режим 2:

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"inn":"2309085638","project_idea":"AI-прогноз спроса для магазинов"}'
```

Компании в базе:

- `7707083893` — ПАО «Сбербанк»
- `7736207543` — ООО «Яндекс»
- `7704217370` — ООО «Интернет Решения»
- `2309085638` — ПАО «Магнит»
- `7707049388` — ПАО «Ростелеком»
- `7712040126` — ПАО «Аэрофлот — российские авиалинии»
- `8401005730` — ПАО «ГМК «Норильский никель»

## Тесты

Через добавленное `.venv`:

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python seed.py
.venv/bin/python -m pytest -q
```

Проверенный результат:

```text
11 passed
```

