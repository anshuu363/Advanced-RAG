.PHONY: install lint format typecheck test check report api ui

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

report:
	uv run python scripts/build_report.py

api:
	uv run uvicorn advrag.api:app --port 8000

ui:
	uv run streamlit run ui/app.py
