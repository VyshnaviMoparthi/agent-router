.PHONY: install lint format typecheck test run docker-build docker-run

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

test:
	pytest --cov=agent_router --cov-report=term-missing

run:
	python -m agent_router serve

docker-build:
	docker build -t agent-router:local .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env agent-router:local
