# pinn_gray_box

Primeira versão de uma **PINN gray-box** para o forno de vidro float: uma rede
neural pequena que prevê a potência de gás natural (`Q̂_NG`) e a temperatura do
banho (`T̂_bath`) obrigada a respeitar o balanço diferencial de energia do forno,
derivado do artigo gray-box do projeto. Treinos, métricas e artefatos ficam
rastreados no **MLflow**; os dados são versionados com **DVC**.

O objetivo desta versão não é acurácia máxima, e sim responder a uma pergunta:
**uma rede pequena com física explícita supera o gray-box estacionário e ainda
entrega parâmetros interpretáveis?** A resposta curta é sim — 43% menos RMSE no
teste que o baseline linear, com `h_u` implícito de 3,41 GJ/t contra 1,42 GJ/t do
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
├── .github/workflows/
│   └── release.yml           # versão por commits → tag + release no GitHub
├── scripts/release.py        # semver a partir de Conventional Commits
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
│   ├── testreport.py         # JUnit → summary.md/report.html + run no MLflow
│   └── cli.py                # prepare | train | tune | test
├── tests/
│   ├── conftest.py           # fixtures com dados sintéticos (sem dataset/MLflow)
│   ├── test_physics.py       # resíduo do balanço e penalidade de bounds
│   ├── test_model.py         # autograd dT/dt, parâmetros físicos, determinismo
│   ├── test_envelope.py      # inclinação implícita de pull e envelope 3,6–6,6
│   └── test_testreport.py    # relatório de testes (inclusive o caminho de falha)
└── artifacts/
    ├── runs/                 # saídas locais por run (ignorado pelo git)
    └── test_reports/         # junit.xml, summary.md, report.html (idem)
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
| `make tests` | roda a suíte pytest e registra o relatório local + run no MLflow |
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

Run final: `7e246d522bef4bfd847c79ffb2d4896a` (`best-physics_base_wide`,
experimento `pinn_gray_box`).

| Split | PINN RMSE | Baseline OLS RMSE | PINN viés |
|---|---|---|---|
| treino | 1,85 MW | 2,60 MW | +0,03 MW |
| validação | 2,53 MW | 3,61 MW | −0,93 MW |
| teste | 3,40 MW | 5,98 MW | −2,83 MW |

Parâmetros: `η_c(1150 °C) = 0,576`, `h_u = 1965 MJ/t`, `Q_0 = 13,2 MW`
(+0,68 MW/ano), inclinação implícita de pull = 3,41 GJ/t.

O viés de −2,8 MW no teste vem de uma mudança de regime: boosting ligado em 93,6%
do teste contra 24,2% do treino, com pull médio 27% maior. O modelo acerta a
inclinação e erra o nível de um regime que nunca viu — análise completa em
[`docs/treinamento_resultados.md`](docs/treinamento_resultados.md).

---

## Testes

```bash
make tests        # 27 casos, ~3 s
```

Os testes cobrem o sinal/unidades do resíduo físico, a derivada `dT/dt` do
autograd contra diferenças finitas, a linearidade de `η_c(T)`, o determinismo do
treino e o envelope de inclinação de pull. Nada depende do dataset real ou do
MLflow: as fixtures montam uma janela sintética.

Os resultados ficam em dois lugares:

- **local** — `artifacts/test_reports/report.html` (abra no navegador),
  `summary.md`, `junit.xml` e `test_summary.json`;
- **MLflow** — um run com tag `stage=tests` no experimento `pinn_gray_box`,
  com as contagens em `tests_passed` / `tests_failed` / `tests_skipped` e os
  quatro arquivos em `tests/`.

Foi esse teste de derivada que expôs um fator `t_std` aplicado duas vezes em
`C_p·dT/dt` (RMSE de teste foi de 3,59 para 3,40 MW após a correção).

---

## Versionamento (releases)

O workflow `.github/workflows/release.yml` roda a cada push em `main`/`master`
(também pode ser disparado à mão em *Actions → release → Run workflow*):

1. `scripts/release.py` lê a última tag `vX.Y.Z` e classifica os commits desde
   então pelos prefixos de Conventional Commits;
2. calcula a próxima versão — `BREAKING CHANGE` sobe a *minor* (em 0.x) ou a
   *major* (a partir de 1.0), `feat` sobe a *minor* (ou *patch* em 0.x), `fix` e
   `perf` sobem a *patch*; `docs`/`chore`/`test`/`ci` sozinhos não abrem release;
3. grava a versão no `pyproject.toml`, roda `uv build` (sdist + wheel);
4. commita `chore(release): vX.Y.Z [skip ci]`, cria a tag anotada e publica a
   release no GitHub com as notas geradas e os dois artefatos anexados.

A primeira execução (sem tags) publica `v0.1.0`, a versão atual do
`pyproject.toml`. Para conferir o que sairia antes de enviar:

```bash
python scripts/release.py
```

O push de volta para `main` usa o `GITHUB_TOKEN`; se a branch estiver protegida,
libere o push do `github-actions[bot]` (ou remova esse passo e deixe só a tag e a
release).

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
