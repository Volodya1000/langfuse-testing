# Оценка RAG

Стенд запускает три сценария на одном наборе вопросов. `openwebui` обращается к встроенному RAG Open WebUI. `global` и `local_ppr` передают соответствующий `search_mode` в GraphRAG API. Ответы оценивает Ragas с LLM-судьёй через vLLM. Для метрик семантического сходства стенд загружает модель представлений Hugging Face локально.

## Подготовка

Требуется Python 3.12 и uv либо Docker с Compose v2.24+. Скопируйте шаблон настроек.

Linux:

```bash
cp -n .env.example .env
uv sync --locked
```

PowerShell:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
uv sync --locked
```

| Сервис | Адрес при запуске на хосте | Настройка |
| --- | --- | --- |
| GraphRAG | `http://localhost:8001/v1/chat/completions` | `GRAPH_RAG_URL`, `GRAPH_RAG_TOKEN`, `GRAPH_RAG_TOP_K` |
| Судья vLLM | `http://localhost:8000/v1` | `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY` |
| Open WebUI | `http://localhost:3000/api/chat/completions` | `OPENWEBUI_URL`, `OPENWEBUI_TOKEN`, `OPENWEBUI_MODEL_ID` |
| Langfuse | `http://localhost:3001` | `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` |

GraphRAG и vLLM запускаются отдельно. Для сценариев GraphRAG нужен индекс корпуса и работающий API. Генератор ответов задаётся в конфигурации GraphRAG. vLLM должен предоставлять OpenAI-совместимый Chat Completions API и имя модели из `JUDGE_MODEL`, по умолчанию `gemma-4-e4b-it`. Если измените `VLLM_API_KEY` в GraphRAG Compose, задайте то же значение в `JUDGE_API_KEY` стенда. `JUDGE_EXTRA_BODY_JSON` управляет дополнительными параметрами vLLM, включая отключение режима thinking в шаблоне Gemma. Если сервер использует другой шаблон, укажите поддерживаемые параметры. `EMB_MODEL`, `EMB_REVISION` и `EMB_DEVICE` задают модель представлений, её ревизию и устройство. Первый запуск может загружать веса FRIDA в локальный кэш Hugging Face.

### Настройка Open WebUI

1. Создайте подключение OpenAI-совместимого провайдера для модели генерации. Получите доступный модели API-ключ Open WebUI и задайте `OPENWEBUI_TOKEN`. Задайте точный ID целевой модели в `OPENWEBUI_MODEL_ID`.
2. Загрузите PDF корпуса, дождитесь обработки и соберите все документы в одной коллекции. Задайте её ID в `OPENWEBUI_KNOWLEDGE_ID`. Если модель уже привязана к этой коллекции в Workspace → Models, оставьте поле пустым. Для явного перечисления файлов или коллекций используйте `OPENWEBUI_BODY_JSON`, например `{"files":[{"type":"collection","id":"your-collection-id"}]}`.
3. У модели должна быть включена предварительная загрузка файлов и настроен встроенный поиск по документам. Стенд по умолчанию передаёт `params.function_calling=legacy`, чтобы Open WebUI добавлял найденный текст перед генерацией. Зафиксируйте настройки поиска и модель при сравнении. Проверьте, что при первом запросе ответ содержит `sources[].document` с текстом фрагментов.

[Документация Open WebUI по Chat Completions, коллекциям и источникам](https://docs.openwebui.com/reference/api-endpoints/)

## Данные и Langfuse

В `data/full_test.csv` 110 вопросов с эталонными ответами по 11 документам. В `data/questions/` по 10 вопросов на документ. Короткие имена CSV подходят для файловых систем Linux. `data/questions/manifest.json` содержит исходные имена, названия PDF из `answer_source` и SHA-256 копий. `answer_source` хранится как метаданные и в результатах. Каждый запрос к целевой системе содержит только общий системный промпт и вопрос.

```bash
uv run --locked python -m import_dataset --validate-only
uv run --locked python -m import_dataset
```

Первая команда проверяет CSV и сохраняет манифест с числом вопросов по документам и контрольными суммами. Вторая использует ключи проекта Langfuse. Повторный импорт обновляет записи с теми же идентификаторами, которые зависят от имени датасета, вопроса и имени документа. Удалённые из CSV записи остаются в Langfuse до архивации. Для загрузки другого CSV укажите `--csv` и при необходимости `--dataset`.

По умолчанию эксперимент читает локальный CSV. `--dataset-source langfuse` читает активные записи именованного датасета. `--langfuse` публикует готовые результаты через SDK после локальной оценки. При загрузке из Langfuse результаты привязаны к элементам датасета. Для этих режимов задайте оба ключа проекта.

[Документация Langfuse по датасетам](https://langfuse.com/docs/evaluation/experiments/datasets)

## Запуск

Выполните по одному вопросу для проверки развёртывания.

```bash
uv run --locked python main.py --scenario openwebui --limit 1
uv run --locked python main.py --scenario global --limit 1
uv run --locked python main.py --scenario local_ppr --limit 1
```

Без `--limit` обрабатывается весь выбранный датасет. `--scenario` переопределяет `SCENARIO` из `.env`. `CONCURRENCY_LIMIT` ограничивает число вопросов в обработке и число соединений к каждому из сервисов. `TARGET_TIMEOUT_SECONDS` задаёт тайм-аут запроса ответа, `METRIC_TIMEOUT_SECONDS` задаёт тайм-аут вычисления одной метрики.

### Docker

Compose запускает оценочный стенд в сети GraphRAG `ontorag_default`. Сначала запустите основной Compose-проект, чтобы он создал сеть. Если используется другое имя сети, укажите `RAG_DOCKER_NETWORK`. Адреса внутри сети задают `DOCKER_GRAPH_RAG_URL`, `DOCKER_OPENWEBUI_URL`, `DOCKER_JUDGE_BASE_URL` и `DOCKER_LANGFUSE_HOST`. По умолчанию используются имена сервисов `api:8001`, `open-webui:8080`, `vllm:8000` и `langfuse-web:3000`. Для доступа к базовой линии и Langfuse соответствующие сервисы должны быть доступны в общей сети. Для внешних сервисов можно указать другие адреса, в том числе `host.docker.internal` для доступного контейнеру порта хоста. Контейнер работает от UID/GID 1000 по умолчанию. На Linux с другими UID/GID задайте `RUNNER_UID` и `RUNNER_GID` в `.env` перед сборкой, чтобы контейнер мог писать в `results/`.

```bash
mkdir -p results
EVAL_GIT_REVISION=$(git rev-parse HEAD) docker compose build evaluator
docker compose run --rm evaluator --scenario openwebui --limit 1
docker compose run --rm evaluator --scenario global --limit 1
docker compose run --rm evaluator --scenario local_ppr --limit 1
```

В PowerShell используйте `New-Item -ItemType Directory -Force results`, затем задайте `$env:EVAL_GIT_REVISION = git rev-parse HEAD` и выполните `docker compose build evaluator`. Для валидации CSV из контейнера используйте `docker compose run --rm --entrypoint python evaluator -m import_dataset --validate-only`. Без аргументов контейнер выводит справку.

## Результаты

Каждый запуск создаёт каталог `results/<имя-запуска>/`.

- `manifest.json` содержит сценарий, параметры запуска, состав датасета, идентификаторы выбранных вопросов, версии зависимостей и состояние выполнения. Значения ключей исключены. Для `OPENWEBUI_BODY_JSON` и `JUDGE_EXTRA_BODY_JSON` сохраняются SHA-256 канонического JSON. Полные тела с дополнительными параметрами остаются в `.env`.
- `questions.json` и `questions.csv` содержат вопросы, эталоны, ответы, возвращённые системой тексты контекста, время запроса и баллы. Для GraphRAG используется `retrieved_contexts` из API, содержащий контекст, переданный генератору. Для Open WebUI используется текст фрагментов в `sources[].document`.
- `summary.json` и `summary.csv` содержат среднее по валидным значениям и число валидных результатов и ошибок на метрику. JSON также содержит количество полностью успешных, частичных и неуспешных вопросов.

Рассчитываются ContextPrecision, ContextRecall, Faithfulness, AnswerSimilarity, FactualCorrectness, AnswerCorrectness и AnswerRelevancy. Если текст контекста недоступен через ответ API, зависящие от него метрики получают ошибку. Ошибки, тайм-ауты и нечисловые результаты сохраняются как `null` в JSON и пустое поле в CSV с пояснением. Даже если обработка остальных вопросов завершилась, при неполных результатах код выхода равен 1.

```bash
uv run --locked python -m unittest discover -s tests -v
```

### Единица оценки контекста

GraphRAG API возвращает собранный контекст как один элемент `retrieved_contexts`; Open WebUI возвращает отдельные найденные фрагменты. Поэтому ContextPrecision оценивает эти списки с разной детализацией: для одного элемента она не характеризует ранжирование фрагментов. Учитывайте это при сопоставлении сценариев и сохраняйте исходные тексты контекста вместе с оценками.
