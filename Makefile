.PHONY: up down health seed test eval load gate use-baseline use-candidate clean check-llm traces verify-document-update verify-restart

COMPOSE ?= docker compose
CONFIG ?= baseline
CONCURRENCY ?= 1

up:
	@test -f config/active.json || cp config/baseline.json config/active.json
	$(COMPOSE) up -d --build --wait

down:
	$(COMPOSE) down

health:
	uv run python tools/health.py

seed:
	$(COMPOSE) exec -T app uv run python -m app.seed
	uv run python tools/seed_domain.py

test:
	uv run pytest -q

gate: test

check-llm:
	uv run python -c "from tools.health import check_llm, load_env; load_env(); raise SystemExit(not check_llm())"

eval: check-llm
	uv run python eval/run.py --config $(CONFIG) --repeats 2

load: check-llm
	uv run python eval/load.py --config $(CONFIG) --concurrency $(CONCURRENCY)

traces:
	uv run python -m tools.export_demo_traces

verify-document-update:
	$(COMPOSE) exec -T app uv run python - < tools/verify_document_update.py

verify-restart:
	uv run python -m tools.verify_restart --compose "$(COMPOSE)"

use-baseline:
	cp config/baseline.json config/active.json
	$(COMPOSE) up -d --no-deps --force-recreate --wait app

use-candidate:
	cp config/candidate.json config/active.json
	$(COMPOSE) up -d --no-deps --force-recreate --wait app

clean:
	$(COMPOSE) down -v
