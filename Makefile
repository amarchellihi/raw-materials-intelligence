.PHONY: install dev test lint run dashboard clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,dashboard,llm]"

test:
	pytest

lint:
	ruff check src tests

run:
	rmi run --config config/settings.yaml

dashboard:
	streamlit run src/rmi/dashboard/app.py

clean:
	rm -rf data/cache data/processed outputs .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
