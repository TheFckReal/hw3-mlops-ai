CREATE EXTENSION IF NOT EXISTS vector;

-- Векторный индекс базы знаний. Устаревшие фрагменты остаются в таблице, но active=false
-- исключает их из обычного поиска. Повторная загрузка той же версии обновляет строку.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id text PRIMARY KEY,
    document_id text NOT NULL,
    version integer NOT NULL,
    ordinal integer NOT NULL,
    title text NOT NULL,
    body text NOT NULL,
    scope text NOT NULL,
    tenant_id text,
    active boolean NOT NULL,
    index_version text NOT NULL,
    embedding vector(384) NOT NULL
);

-- Диалоги и реплики. Незавершенный запрос не попадает в историю: ее читают только
-- сообщения запросов со статусом completed или limited.
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id text PRIMARY KEY,
    user_id text NOT NULL,
    tenant_id text NOT NULL,
    workspace text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS requests (
    request_id text PRIMARY KEY,
    conversation_id text NOT NULL,
    user_id text NOT NULL,
    tenant_id text,
    workspace text NOT NULL DEFAULT '',
    idempotency_key text,
    fingerprint text NOT NULL,
    status text NOT NULL,
    config_name text NOT NULL,
    prompt_version text NOT NULL,
    index_version text NOT NULL,
    answer text NOT NULL DEFAULT '',
    sources jsonb NOT NULL DEFAULT '[]',
    tools jsonb NOT NULL DEFAULT '[]',
    error text NOT NULL DEFAULT '',
    ttft_ms double precision,
    started_at timestamptz NOT NULL DEFAULT now(),
    attempt_timeout_seconds double precision NOT NULL DEFAULT 60,
    finished_at timestamptz
);

-- В старых запросах tenant не записывался; угадывать его небезопасно.
ALTER TABLE requests ADD COLUMN IF NOT EXISTS tenant_id text;
-- Для существующих строк без сохраненного бюджета сохраняем прежний срок восстановления.
ALTER TABLE requests ADD COLUMN IF NOT EXISTS attempt_timeout_seconds double precision NOT NULL DEFAULT 60;

-- При обновлении старой схемы восстанавливаем workspace из первого запроса владельца.
-- Неоднозначные старые данные требуют отдельного аудита.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = 'conversations' AND column_name = 'workspace'
    ) THEN
        ALTER TABLE conversations ADD COLUMN workspace text NOT NULL DEFAULT '';
        UPDATE conversations c SET workspace = COALESCE((
            SELECT r.workspace FROM requests r
            WHERE r.conversation_id = c.conversation_id AND r.user_id = c.user_id
            ORDER BY r.started_at, r.request_id LIMIT 1
        ), '');
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS requests_idempotency
    ON requests (user_id, workspace, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS requests_one_running
    ON requests (conversation_id)
    WHERE status = 'running';

CREATE TABLE IF NOT EXISTS messages (
    message_id text PRIMARY KEY,
    conversation_id text NOT NULL,
    request_id text NOT NULL,
    role text NOT NULL,
    content text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS proposals (
    proposal_id text PRIMARY KEY,
    conversation_id text NOT NULL,
    user_id text NOT NULL,
    workspace text NOT NULL DEFAULT '',
    service_id text NOT NULL,
    subject text NOT NULL,
    description text NOT NULL,
    priority text NOT NULL,
    status text NOT NULL,
    idempotency_key text,
    domain_idempotency_key text,
    confirmation_safe boolean NOT NULL DEFAULT false,
    ticket_id text,
    created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE proposals ADD COLUMN IF NOT EXISTS domain_idempotency_key text;
-- Старые open-записи могли уже создать тикет с неизвестным клиентским ключом.
ALTER TABLE proposals ADD COLUMN IF NOT EXISTS confirmation_safe boolean NOT NULL DEFAULT false;

-- Источник истины памяти. Векторная таблица — только индекс и может отставать.
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id text PRIMARY KEY,
    user_id text NOT NULL,
    memory_key text NOT NULL,
    value text NOT NULL,
    version integer NOT NULL,
    deleted boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, memory_key)
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    fact_id text PRIMARY KEY,
    user_id text NOT NULL,
    embedding vector(384) NOT NULL
);

CREATE TABLE IF NOT EXISTS spans (
    span_id text PRIMARY KEY,
    request_id text NOT NULL,
    name text NOT NULL,
    duration_ms double precision NOT NULL,
    attributes jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id text PRIMARY KEY,
    request_id text NOT NULL,
    model text NOT NULL,
    prompt_version text NOT NULL,
    input_tokens integer NOT NULL,
    output_tokens integer NOT NULL,
    latency_ms double precision NOT NULL,
    ttft_ms double precision,
    status text NOT NULL,
    attempt integer NOT NULL,
    estimated boolean NOT NULL,
    cost_usd double precision,
    error text NOT NULL DEFAULT ''
);
