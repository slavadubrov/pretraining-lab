.DEFAULT_GOAL := help
.PHONY: help setup predict train format lint types scan test check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

# ---- On a laptop CPU ----------------------------------------------------------

predict: ## Train two tiny decoders on one paragraph and print their losses
	uv run --locked python prediction.py

train: generated/direct/report.json ## Train a small decoder on public abstracts; writes generated/
	@echo "Losses and scores: generated/direct/report.json"
	@echo "Model and tokenizer: generated/direct/model/"

generated/direct/report.json: | generated/data/manifest.json
	uv run --locked python train.py generated/data generated/direct

generated/data/manifest.json:
	uv run --locked python prepare.py generated/data

# ---- Checks -------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests; no download, no GPU
	uv run --locked pytest -q

check: lint types scan test ## Everything above; run it before a commit
