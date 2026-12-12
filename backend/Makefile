# Windows-friendly commands. Activate the virtualenv first, or pass PYTHON=...
# On Windows without GNU make use: .\scripts\dev.ps1 <target>

PYTHON ?= python

.PHONY: db-up db-down db-reset migrate migrate-test test run worker purge

db-up:
	docker compose up -d --wait db

db-down:
	docker compose down

db-reset:
	$(PYTHON) scripts/manage.py db-reset

migrate:
	$(PYTHON) scripts/manage.py migrate

migrate-test:
	$(PYTHON) scripts/manage.py migrate-test

test:
	$(PYTHON) scripts/run_tests.py

run:
	$(PYTHON) -m uvicorn app.api.main:create_app --factory --reload --host 127.0.0.1 --port 8000

worker:
	$(PYTHON) -m app.cli worker

purge:
	$(PYTHON) -m app.cli purge --yes
