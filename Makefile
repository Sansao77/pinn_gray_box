# ──────────────────────────────────────────────────────────────────────────────
# pinn_gray_box — dados versionados com DVC + treino rastreado no MLflow
#
#   make setup       ambiente + dependências + `dvc pull`
#   make dataset     reconstrói o dataset da PINN e versiona com `dvc add`
#   make tune        grid de hiperparâmetros e treino da melhor configuração
#   make walkforward valida em folds walk-forward (generalização temporal)
#   make ensemble    ensemble de sementes (incerteza + média robusta)
#   make test        reavalia um run já treinado direto do MLflow
#
# Variáveis sobrescrevíveis:
#   make train CONFIG=configs/base.yaml EPOCHS=200 RUN_NAME=teste
#   make test  RUN_ID=7092a32bade14514b0bac1ac07f96885
# ──────────────────────────────────────────────────────────────────────────────

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.ONESHELL:
.DEFAULT_GOAL := help

PY        := .venv/bin/python
DVC       := .venv/bin/dvc
UV        ?= uv

CONFIG    ?= configs/base.yaml
GRID      ?= configs/grid.yaml
EPOCHS    ?= 150
GRID_EPOCHS ?= 120
WF_FOLDS  ?= 4
SEEDS     ?= 42,43,44,45,46
RUN_ID    ?=
RUN_NAME  ?=
DATASET   ?= data/processados/pinn_v1_dataset.parquet
TESTS_DIR ?= artifacts/test_reports

MLFLOW_URI ?= http://127.0.0.1:5000
export MLFLOW_TRACKING_URI := $(MLFLOW_URI)

# ── ajuda ─────────────────────────────────────────────────────────────────────
.PHONY: help
help:  ## mostra esta ajuda
	@echo "pinn_gray_box — alvos disponíveis:"
	@grep -hE '^[a-zA-Z0-9_.-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  MLflow esperado em $(MLFLOW_URI)"

# ── setup ─────────────────────────────────────────────────────────────────────
.PHONY: check-venv
check-venv:  ## aborta com instrução clara se o ambiente não existir
	@test -x $(PY) || { echo "Sem ambiente: rode 'make setup' antes."; exit 1; }

.PHONY: setup
setup:  ## cria o ambiente, instala deps e baixa os dados do DVC
	$(UV) sync --all-groups
	$(MAKE) data-pull
	$(MAKE) mlflow-check
	@echo "Ambiente pronto. Próximo passo: make dataset && make tune"

.PHONY: torch-cpu
torch-cpu: check-venv  ## troca o torch pela build CPU (evita ~2 GB de CUDA)
	$(UV) pip install --reinstall torch --index-url https://download.pytorch.org/whl/cpu

.PHONY: mlflow-check
mlflow-check:  ## verifica se o servidor MLflow está acessível
	@$(PY) -c "import os, urllib.request; u = os.environ.get('MLFLOW_TRACKING_URI', '$(MLFLOW_URI)'); urllib.request.urlopen(u.rstrip('/') + '/health', timeout=3); print('MLflow OK em', u)" 2>/dev/null \
		|| { echo "MLflow inacessível em $(MLFLOW_URI)."; echo "Suba o servidor do MLflow ou rode com MLFLOW_URI=<url>."; exit 1; }

.PHONY: mlflow-ui
mlflow-ui:  ## imprime a URL da interface do MLflow
	@echo "$(MLFLOW_URI)/#/experiments"

# ── dados (DVC) ───────────────────────────────────────────────────────────────
.PHONY: data-pull data-push data-status
data-pull: check-venv  ## baixa os dados versionados do remoto S3/MinIO
	@$(DVC) pull
data-push: check-venv  ## envia os dados/artefatos versionados novos para o remoto
	@$(DVC) push
data-status: check-venv  ## mostra o que está fora de sincronia com o DVC
	@$(DVC) data status

.PHONY: dataset
dataset: check-venv  ## reconstrói o parquet da PINN e registra a versão no DVC
	$(PY) -m pinn_gray_box prepare --config $(CONFIG) --output $(DATASET)
	$(DVC) add $(DATASET)

# ── treino / avaliação (MLflow) ───────────────────────────────────────────────
.PHONY: train
train: check-venv mlflow-check  ## treina uma configuração e loga no MLflow
	$(PY) -m pinn_gray_box train --config $(CONFIG) --epochs $(EPOCHS) \
		$(if $(RUN_NAME),--run-name $(RUN_NAME))

.PHONY: tune
tune: check-venv mlflow-check  ## roda o grid, escolhe por validação e treina a melhor config
	$(PY) -m pinn_gray_box tune --grid $(GRID) --epochs $(GRID_EPOCHS) --train-best

.PHONY: walkforward
walkforward: check-venv mlflow-check  ## valida em 4 folds walk-forward purgados
	$(PY) -m pinn_gray_box walkforward --folds $(WF_FOLDS) --epochs $(EPOCHS) \
		$(if $(RUN_NAME),--run-name $(RUN_NAME))

.PHONY: ensemble
ensemble: check-venv mlflow-check  ## treina o ensemble de sementes e reporta a incerteza
	$(PY) -m pinn_gray_box ensemble --seeds $(SEEDS) --epochs $(EPOCHS) \
		$(if $(RUN_NAME),--run-name $(RUN_NAME))

.PHONY: test
test: check-venv mlflow-check  ## reavalia no split de teste um run salvo no MLflow
	@test -n "$(RUN_ID)" || { echo "uso: make test RUN_ID=<run-id>"; exit 1; }
	$(PY) -m pinn_gray_box test --run-id $(RUN_ID)

.PHONY: tests
tests: check-venv  ## roda o pytest e registra o relatório local + run no MLflow
	@mkdir -p $(TESTS_DIR)
	@set +e; \
	$(PY) -m pytest -q --junitxml=$(TESTS_DIR)/junit.xml; \
	rc=$$?; \
	$(PY) -m pinn_gray_box.testreport $(TESTS_DIR)/junit.xml; \
	echo "relatórios: $(TESTS_DIR)/report.html"; \
	exit $$rc

.PHONY: pipeline
pipeline: setup dataset tune  ## caminho completo: ambiente + dados + tuning + treino

# ── utilidades ────────────────────────────────────────────────────────────────
.PHONY: clean
clean:  ## remove saídas locais de treino (não toca no MLflow nem no DVC)
	rm -rf artifacts/runs/tuning
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

.PHONY: clean-all
clean-all: clean  ## remove também todos os artefatos locais
	rm -rf artifacts
