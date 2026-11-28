# RAHBAR starter Makefile. `make` or `make help` lists the targets.
# Targets marked (needs yours) work once you have written the Dockerfiles or manifests.

SHELL := /bin/bash
NS ?= rahbar
TAG ?= dev
PROFILE ?= minikube
KUBE_CONTEXT ?= $(PROFILE)
OVERLAY ?= dev
CLUSTER_CPUS ?= 4
CLUSTER_MEMORY ?= 6144
DEV_PORT ?= 8000
PY ?= python3
VENV ?= .venv
CORPUS_PATH ?= corpus/raw
BIN := $(abspath $(VENV))/bin
KUBECTL := kubectl --context "$(KUBE_CONTEXT)"
MINIKUBE := minikube -p "$(PROFILE)"
# The Ingress address. On Linux this is the minikube IP. On macOS or Windows with the
# docker driver, run `minikube tunnel` in another terminal and use INGRESS_IP=127.0.0.1.
INGRESS_IP ?= $(shell $(MINIKUBE) ip 2>/dev/null)
HOST ?= rahbar.local
API_URL ?= http://$(INGRESS_IP)

.DEFAULT_GOAL := help
.PHONY: help install test test-live lint dev cluster images apply secret corpus-load index ask fetch eval eval-fixtures check up

help: ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

install: ## create .venv and install the api, indexer and tool dependencies
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -r api/requirements-dev.txt -r indexer/requirements-dev.txt

test: ## run the API, indexer and eval tests (live model tests are opt-in)
	cd api && $(BIN)/pytest -q --cov=app --cov-fail-under=60
	cd indexer && $(BIN)/pytest -q
	$(BIN)/pytest -q tests

test-live: ## also run the indexer cases with the configured real Ollama embedding model
	RAHBAR_LIVE_TESTS=1 OLLAMA_URL="$(or $(OLLAMA_URL),http://127.0.0.1:11434)" $(MAKE) test

lint: ## ruff and mypy over everything in Python
	$(BIN)/ruff check api indexer eval corpus k8s
	cd api && $(BIN)/mypy app
	cd indexer && $(BIN)/mypy pipeline

dev: ## run the API with stubs on http://localhost:8000, serving the chat UI too
	cd api && SERVE_UI_DIR=../ui RETRIEVER=stub LLM_PROVIDER=stub $(BIN)/uvicorn app.main:app --reload --port "$(DEV_PORT)"

cluster: ## start minikube with Calico, then enable metrics-server and ingress
	$(MINIKUBE) start --driver=docker --cni=calico --memory="$(CLUSTER_MEMORY)" --cpus="$(CLUSTER_CPUS)"
	$(MINIKUBE) addons enable metrics-server
	$(MINIKUBE) addons enable ingress

images: ## build the three images and load them into minikube (needs yours: Dockerfiles)
	docker build -t rahbar-api:$(TAG) api
	docker build -t rahbar-indexer:$(TAG) indexer
	docker build -t rahbar-ui:$(TAG) ui
	$(MINIKUBE) image load rahbar-api:$(TAG)
	$(MINIKUBE) image load rahbar-indexer:$(TAG)
	$(MINIKUBE) image load rahbar-ui:$(TAG)

apply: ## render and apply the selected overlay and Ollama endpoint
	set -o pipefail; $(BIN)/python k8s/render.py "k8s/overlays/$(OVERLAY)" \
	  --profile "$(PROFILE)" --namespace "$(NS)" --image-tag "$(TAG)" --ingress-host "$(HOST)" \
	  $(if $(IMAGE_PREFIX),--image-prefix "$(IMAGE_PREFIX)") \
	  $(if $(OLLAMA_URL),--ollama-url "$(OLLAMA_URL)") $(if $(OLLAMA_IP),--ollama-ip "$(OLLAMA_IP)") \
	  | $(KUBECTL) apply -f -

secret: ## create the LLM key Secret from the LLM_API_KEY variable; never from a file
	@test -n "$$LLM_API_KEY" || { echo "export LLM_API_KEY=... first"; exit 1; }
	$(KUBECTL) create secret generic rahbar-secret -n $(NS) \
	  --from-literal=LLM_API_KEY="$$LLM_API_KEY" --dry-run=client -o yaml | $(KUBECTL) apply -f -

corpus-load: ## copy corpus/raw/ into the rahbar-corpus PVC (run `make fetch` first)
	@test -f "$(CORPUS_PATH)/_index.json" || { echo "missing $(CORPUS_PATH)/_index.json"; exit 1; }
	$(KUBECTL) apply -n "$(NS)" -f k8s/tools/corpus-loader.yaml
	$(KUBECTL) wait --for=condition=Ready pod/corpus-loader -n $(NS) --timeout=120s
	set -o pipefail; tar -C "$(CORPUS_PATH)" --exclude=_out --exclude=_ingestion -cf - . | $(KUBECTL) exec -i -n $(NS) corpus-loader -- tar xf - -C /corpus
	$(KUBECTL) exec -n $(NS) corpus-loader -- ls -la /corpus
	$(KUBECTL) delete pod corpus-loader -n $(NS) --wait=true

up: ## clean clone to answered question: cluster, images, apply, corpus, wait for the index
	$(MAKE) cluster images apply corpus-load
	$(KUBECTL) wait --for=condition=complete job/indexer -n $(NS) --timeout=30m
	$(KUBECTL) rollout status deployment/api -n $(NS) --timeout=5m

index: ## run the indexer once, from the CronJob's template (needs yours: CronJob reindex)
	$(KUBECTL) create job --from=cronjob/reindex reindex-$$(date +%s) -n $(NS)
	@echo "watch it with: kubectl get jobs -n $(NS) -w"

ask: ## ask through the Ingress: make ask Q="What CGPA puts a student on academic warning?"
	@curl -s -X POST "$(API_URL)/api/ask" -H "Host: $(HOST)" \
	  -H 'Content-Type: application/json' -d "$$(Q="$(Q)" $(PY) -c 'import json,os; print(json.dumps({"question": os.environ["Q"]}))')" \
	  | $(PY) -m json.tool

fetch: ## download the documents listed in corpus/sources.yaml
	$(BIN)/python corpus/fetch.py

eval: ## score eval/golden.yaml through the Ingress and apply the CI gate
	$(BIN)/python eval/run_eval.py --api "$(API_URL)" --host "$(HOST)"

eval-fixtures: ## score the CI fixture golden set against a local `make dev`
	$(BIN)/python eval/run_eval.py --api "http://localhost:$(DEV_PORT)" --golden eval/fixtures/golden.fixture.yaml --out /tmp/rahbar-fixture-results.json

check: ## run the submission checker
	$(PY) scripts/check_submission.py
