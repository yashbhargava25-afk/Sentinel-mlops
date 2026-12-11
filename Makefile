.PHONY: help install lint fmt test train serve drift-check docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with dev + boosting extras (editable)
	pip install -e ".[dev,boosting]"

lint: ## Run ruff lint checks
	ruff check .

fmt: ## Auto-format with ruff
	ruff check --fix .
	ruff format .

test: ## Run the pytest suite
	pytest -v

train: ## Run validation, multi-model tuning, MLflow tracking & promotion
	python -m mlpipe.cli train

serve: ## Serve the FastAPI inference API & Control Center dashboard on :8000
	python -m mlpipe.cli serve

drift-check: ## Simulate severe drift and trigger closed-loop retraining
	python -m mlpipe.cli drift-check --simulate-drift

docker: ## Build and launch MLflow + FastAPI + Drift Monitor stack
	docker compose up --build

clean: ## Remove generated artifacts
	rm -rf models artifacts mlruns data/dataset.csv .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
