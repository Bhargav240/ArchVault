.PHONY: dev seed test eval

dev:
	uv run uvicorn app.main:app --reload

seed:
	uv run python -m scripts.seed

test:
	uv run ruff check . && uv run mypy --strict app tests scripts && uv run pytest -v

eval:
	uv run python -m scripts.eval_extraction
