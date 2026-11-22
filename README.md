# pinn_gray_box

Primeira versão de uma **PINN gray-box** para o forno de vidro float: uma rede
neural pequena que prevê a potência de gás natural (`Q̂_NG`) e a temperatura do
banho (`T̂_bath`) obrigada a respeitar o balanço diferencial de energia do forno,
derivado do artigo gray-box do projeto. Treinos, métricas e artefatos ficam
rastreados no **MLflow**; os dados são versionados com **DVC**.

O objetivo desta versão não é acurácia máxima, e sim responder a uma pergunta:
**uma rede pequena com física explícita supera o gray-box estacionário e ainda
entrega parâmetros interpretáveis?** A resposta curta é sim — 40% menos RMSE no
teste que o baseline linear, com `h_u` implícito de 3,56 GJ/t contra 1,42 GJ/t do
baseline (envelope do artigo: 3,6–6,6 GJ/t).

📄 Documentação: [`docs/arquitetura.md`](docs/arquitetura.md) (como o modelo é
montado) e [`docs/treinamento_resultados.md`](docs/treinamento_resultados.md)
(treinamento, grid, resultados e testes).

---

## Tecnologias

| Camada | Escolha |
|---|---|
| Linguagem | Python 3.14 (`.python-version`), gerenciado por `uv` |
| Modelagem | PyTorch (autograd para `dT/dt`) |
| Dados | pandas, pyarrow, parquet |
| Experimentos | MLflow (tracking + registry, backend Postgres, artefatos em S3/MinIO) |
| Versionamento de dados | DVC com remote S3/MinIO |
| Gráficos | matplotlib |
| Config | YAML + dataclasses |
| Automação | `Makefile` |

Sem GPU: treino completo em CPU (~25 s para 150 épocas).

---

## Lógica do modelo

A rede recebe cinco entradas medidas —

```
[t_hours, ṁ (t/h), P_B (MW), T_crown (°C), T_bath (°C)]
```

— e devolve `Q̂_NG` e `T̂_bath`. A segunda saída existe para que a derivada
`dT/dt` seja obtida por autograd e entre no balanço:

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ
```

com três parâmetros identificados junto com a rede:

- `η_c(T)` — eficiência de combustão, linear na temperatura do banho;
- `Q_0(t)` — perdas estruturais, com deriva linear no tempo;
- `h_u` — entalpia útil por tonelada de vidro.

Perda total:

```
L = L_data + λ_physics · L_physics + λ_bounds · L_bounds + λ_temp · L_temp
```

`L_data` ajusta as duas saídas, `L_physics` é o resíduo quadrático do balanço,
`L_bounds` penaliza `η_c ∉ [0,30; 0,60]` e `h_u ∉ [1500; 3000]` MJ/t, e `L_temp`
mantém `T̂` próxima da medição. Detalhes e justificativas em
[`docs/arquitetura.md`](docs/arquitetura.md).

Dados: 16.275 amostras de 30 min (2022-11 a 2024-02), split **cronológico**
70/15/15 com embargo de 3 h entre blocos, para não vazar estado térmico.

---

## Estrutura

```
pinn_gray_box/
├── Makefile                  # setup (DVC) + treino (MLflow) em alvos curtos
├── pyproject.toml            # deps, entry point `pinn-gray-box`
├── uv.lock                   # lockfile uv
├── main.py                   # atalho para o CLI
├── configs/
│   ├── base.yaml             # configuração padrão (logada inteira no MLflow)
│   └── grid.yaml             # grid de hiperparâmetros (6 trials)
├── data/
│   ├── brutos/               # dataset.csv e demais tags (DVC)
│   ├── processados/          # dataset_limpo_co2.parquet, pinn_v1_dataset.parquet (DVC)
│   └── ...                   # dicionários de tags, tarifas, reanálise
├── docs/
│   ├── arquitetura.md        # arquitetura do modelo
│   └── treinamento_resultados.md
├── src/pinn_gray_box/
│   ├── config.py             # dataclasses + merge de overrides
│   ├── data.py               # limpeza, features físicas, scaler, split temporal
│   ├── physics.py            # resíduo do balanço e penalidade de bounds
│   ├── model.py              # MLP + cabeças + parâmetros físicos + autograd
│   ├── train.py              # loop de treino, seleção por validação
│   ├── evaluate.py           # baseline OLS, métricas, artefatos
│   ├── plots.py              # curvas, previsto vs. medido, resíduos, sensibilidade
│   ├── tracking.py           # RunLogger (MLflow) e carregamento de runs
│   └── cli.py                # prepare | train | tune | test
└── artifacts/runs/           # saídas locais por run (ignorado pelo git)
```

---

## Setup

Pré-requisitos: `uv`, `make`, servidor MLflow acessível (padrão
`http://127.0.0.1:5000`) e o remote DVC `gray_box_data` (S3/MinIO em
`127.0.0.1:9000`) configurado em `.dvc/config`.

```bash
make setup      # uv sync + dvc pull + checagem do MLflow
```

Em máquina sem GPU, se o `uv sync` trouxer builds CUDA grandes:

```bash
make torch-cpu
```

Se o MLflow estiver em outro endereço:

```bash
make setup MLFLOW_URI=http://outro-host:5000
```

### Alternativa sem make

```bash
uv sync --all-groups
.venv/bin/dvc pull
.venv/bin/python -m pinn_gray_box prepare
```

---

## Uso

| Comando | O que faz |
|---|---|
| `make dataset` | reconstrói `data/processados/pinn_v1_dataset.parquet`, imprime diagnósticos e versiona com `dvc add` |
| `make train` | treina `configs/base.yaml` e loga no MLflow |
| `make tune` | roda o grid, escolhe por validação e treina a melhor config |
| `make test RUN_ID=...` | recarrega um run do MLflow e reavalia no split de teste |
| `make data-status` / `make data-push` | estado do DVC / envia novos artefatos |
| `make pipeline` | `setup` + `dataset` + `tune` |
| `make help` | lista todos os alvos |

Variáveis úteis: `CONFIG`, `EPOCHS`, `GRID_EPOCHS`, `RUN_NAME`, `RUN_ID`,
`MLFLOW_URI`, `DATASET`.

Equivalente direto no CLI:

```bash
.venv/bin/python -m pinn_gray_box train  --config configs/base.yaml --epochs 150
.venv/bin/python -m pinn_gray_box tune   --grid configs/grid.yaml --epochs 120 --train-best
.venv/bin/python -m pinn_gray_box test   --run-id 7092a32bade14514b0bac1ac07f96885
.venv/bin/python -m pinn_gray_box prepare --output data/processados/pinn_v1_dataset.parquet
```

Adicione `--no-mlflow` para rodar offline (nada é logado).

---

## Resultados da v1

Run final: `7092a32bade14514b0bac1ac07f96885` (`best-physics_base_wide`,
experimento `pinn_gray_box`).

| Split | PINN RMSE | Baseline OLS RMSE | PINN viés |
|---|---|---|---|
| treino | 2,01 MW | 2,60 MW | +0,08 MW |
| validação | 2,53 MW | 3,61 MW | −0,87 MW |
| teste | 3,59 MW | 5,98 MW | −3,00 MW |

Parâmetros: `η_c(1150 °C) = 0,559`, `h_u = 1988 MJ/t`, `Q_0 = 11,9 MW`
(+1,21 MW/ano), inclinação implícita de pull = 3,56 GJ/t.

O viés de −3 MW no teste vem de uma mudança de regime: boosting ligado em 93,6%
do teste contra 24,2% do treino, com pull médio 27% maior. O modelo acerta a
inclinação e erra o nível de um regime que nunca viu — análise completa em
[`docs/treinamento_resultados.md`](docs/treinamento_resultados.md).

---

## MLflow e DVC

Cada run registra a configuração completa, as métricas por época
(`loss_total`, `loss_data`, `loss_physics`, `loss_bounds`, RMSE, `η_c`, `Q_0`), o
modelo com scaler, checkpoint e sete artefatos de avaliação (curvas de perda,
previsto vs. medido, resíduos, paridade, sensibilidade, `test_predictions.csv`,
`identified_parameters.json`).

O dataset processado é versionado pelo DVC (`pinn_v1_dataset.parquet.dvc`); os
dados brutos já estavam. `make data-push` publica novas versões no remote.

Para reproduzir um resultado do zero em outra máquina:

```bash
make setup && make dataset && make test RUN_ID=<id>
```
