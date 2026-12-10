# Запуск и сценарий демонстрации

Нужны Docker Compose и `uv`. Скопируйте `.env.example` в `.env`, задайте `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` и отдельный `DOMAIN_WRITE_TOKEN` (например, из `openssl rand -hex 32`). `.env` не добавляйте в Git. Без `DOMAIN_WRITE_TOKEN` чтение работает, а создание обращений отключено.

```bash
make up
make seed
make health
make test
```

Для полного прогона тестов с PostgreSQL создайте отдельную базу и включите расширение:

```bash
docker compose exec -T postgres createdb -U user nimbus_test
docker compose exec -T postgres psql -U user -d nimbus_test -c 'CREATE EXTENSION IF NOT EXISTS vector'
TEST_DATABASE_URL=postgresql://user:nimbus-password@localhost:5432/nimbus_test make test
```

Чат из терминала: `uv run python tools/chat.py "Какой лимит файла на Team?"`. В Swagger нажмите **Authorize**, введите `dev-student` без префикса `Bearer`; в запросе укажите `conversation_id` и `text`.

## Живая демонстрация

После запуска повторите `make seed`: он не создает дубликаты и не затирает обращения. Ниже запросы выполняются из [Swagger](http://localhost:8453/docs) с токеном `dev-student` и новым `workspace`, например `demo-1`. Во всех связанных запросах используйте тот же workspace.

1. `POST /api/chat`, диалог `upload`, текст «Какой максимальный размер файла у нашей организации? Почему не загружается файл размером 800 МиБ?». Проверьте `get_account`, `search_knowledge`, версию источника и итоговое событие `done`. Сохраните `request_id`. Затем спросите «Есть ли сейчас массовый сбой загрузки?» — в трассе должен появиться `get_service_status`.
2. `POST /api/memory` с `memory_key=platform`, `value=инструкции для Linux`. В новом диалоге `memory` спросите, какой формат инструкций вы попросили запомнить. Проверьте факт в спане памяти. Повторите после `docker compose restart app`; затем удалите факт через `DELETE /api/memory` и проверьте, что он не попадает в новый ответ.
3. В диалоге `upload` попросите подготовить обращение. Получите его ID через `GET /api/proposals?conversation_id=upload&workspace=demo-1`. В `POST /api/proposals/{id}/confirm` задайте `idempotency_key=demo-ticket` и заголовок `X-Test-Fault: lost_write_response_once` (через curl либо другой HTTP-клиент). Первый ответ приложения должен показать попытки `503, 200`. Повторите подтверждение без заголовка: ожидается тот же `ticket_id` и `created=false`.
   Для изменения ещё не подтверждённого черновика сначала отзовите его через `DELETE /api/proposals/{id}?workspace=demo-1` с тем же токеном, затем запросите новый текст. Подтверждение старого ID вернёт `409 stale_proposal`, даже если модель не подготовит новый черновик.
4. Смените токен на `dev-reviewer`, запросите то же обращение у info API и `GET /api/requests/{request_id}` в приложении: оба возвращают 404. Тестами также проверяется, что пользовательский токен сам по себе не дает права на запись в info API.
5. Откройте [Jaeger](http://localhost:16686), выберите сервис `nimbusdesk`, операцию `POST /api/chat` и нажмите **Find Traces**. По тегу `nimbus.request_id=<ID из шага 1>` найдите нужный запрос: внутри видны `agent.llm`, `agent.tool`, `agent.search` и `agent.context`. Для подтверждения обращения выберите операцию `POST /api/proposals/{proposal_id}/confirm`: в спане `agent.create_ticket` тег `write.attempt_statuses` показывает `503, 200` при успешно воспроизведенном сбое. Появление спанов занимает несколько секунд.
6. Выполните `make verify-document-update`. Команда индексирует документ с лимитом 200 МиБ в отдельной временной схеме того же PostgreSQL, затем публикует версию с лимитом 300 МиБ. Ожидается переход `demo_upload_limit:1:0` → `demo_upload_limit:2:0`, новый `index_version` и отсутствие старого фрагмента в результатах. Схема удаляется в конце, основной корпус не меняется.
7. На своем демо-стенде выполните `make verify-restart`. Команда создаст диалог, сделает `docker compose down` (без `-v`) и `up -d --wait`. После запуска она сравнит сохраненный ответ, проверит повтор с тем же `request_id` и убедится по трассе нового сообщения, что история содержит исходные реплики пользователя и ассистента. Трассы Jaeger в памяти переживают перезапуск только приложения, но не пересоздание самого Jaeger; трассы приложения в PostgreSQL остаются.
8. Выполните `make use-candidate`, убедитесь, что `/api/config` возвращает `search_strategy: hybrid_bm25`, и продолжите диалог `upload`. Затем выполните `make use-baseline` и повторите: стратегия станет `dense`, профиль в `done` изменится, а прежние `request_id` и история останутся доступны. Для сравнения сохраните результаты `make eval CONFIG=baseline` и `make eval CONFIG=candidate`, каждый на своей активной конфигурации. Для интеграционных тестов задайте `TEST_DATABASE_URL` отдельной тестовой базы с `vector` и выполните `make test`.
