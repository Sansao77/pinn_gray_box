# pinn_gray_box

**PINN gray-box** para o forno de vidro float (v0.5.0): uma rede neural pequena
que prevê a potência de gás natural (`Q̂_NG`) a partir de uma **janela temporal
de 24 h** de medições e é obrigada a respeitar o balanço diferencial de energia
do forno, derivado do artigo gray-box do projeto. A temperatura do banho entra
como **medição de termopar** — a derivada `dT/dt` vem de diferenças finitas sobre
a série, não de autodiferenciação. Treinos, métricas e artefatos ficam rastreados
no **MLflow**; os dados são versionados com **DVC**.

O objetivo não é acurácia máxima, e sim responder a uma pergunta: **uma rede
pequena com física explícita supera o gray-box estacionário e ainda entrega
parâmetros interpretáveis?** A resposta é sim. No teste a PINN reduz o RMSE em
39% frente ao baseline linear (3,66 MW contra 6,01 MW) e a inclinação implícita
de pull sai em **4,03 GJ/t** — dentro do envelope do artigo (3,6–6,6 GJ/t),
contra 1,42 GJ/t do baseline e 3,41 GJ/t da versão 0.1.0.

📄 Documentação: [`docs/arquitetura.md`](docs/arquitetura.md) (como o modelo é
montado) e [`docs/treinamento_resultados.md`](docs/treinamento_resultados.md)
(treinamento, grid, resultados e testes).

---

## Tecnologias

| Camada | Escolha |
|---|---|
| Linguagem | Python 3.14 (`.python-version`), gerenciado por `uv` |
| Modelagem | PyTorch — TCN causal ou GRU sobre janelas (CPU, ~9 mil parâmetros) |
| Dados | pandas, pyarrow, parquet |
| Experimentos | MLflow (tracking + registry, backend Postgres, artefatos em S3/MinIO) |
| Versionamento de dados | DVC com remote S3/MinIO |
| Gráficos | matplotlib |
| Config | YAML + dataclasses |
| Automação | `Makefile` |

Sem GPU: treino completo em CPU (~1 min para 150 épocas, 16 mil janelas).

---

## Lógica do modelo

A rede recebe uma **janela causal** de 48 amostras (24 h a cada 30 min), com
cinco canais medidos —

```
[t_hours, ṁ (t/h), P_B (MW), T_crown (°C), T_bath (°C)]
    → (batch, 48, 5) → TCN causal → Q̂_NG
```

— e devolve apenas `Q̂_NG` para o último passo da janela. A física entra pelo
balanço diferencial, com o `dT_bath/dt` calculado por **diferenças finitas
centrais** sobre o termopar medido (K/h):

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ
```

com três parâmetros identificados junto com a rede:

- `η_c(T)` — eficiência de combustão, linear na temperatura do banho;
- `Q_0(t)` — perdas estruturais, com deriva linear no tempo;
- `h_u` — entalpia útil por tonelada de vidro.

Perda total:

```
L = L_data + λ_physics · L_physics + λ_bounds · L_bounds
```

`L_data` ajusta `Q̂_NG`, `L_physics` é o resíduo quadrático do balanço e
`L_bounds` penaliza `η_c ∉ [0,30; 0,60]` e `h_u ∉ [1500; 3000]` MJ/t. Como não há
mais `T̂`, não há `λ_temp`. Os parâmetros físicos usam `learning_rate × 50`
(`physics_lr_multiplier`). Detalhes e justificativas em
[`docs/arquitetura.md`](docs/arquitetura.md).

Dados: 16.275 amostras de 30 min (2022-11 a 2024-02), split **cronológico**
70/15/15 com embargo de 3 h entre blocos. As janelas são montadas **dentro de
cada split**, e as primeiras 47 linhas de cada bloco servem só de aquecimento —
nenhuma janela atravessa a fronteira entre treino, validação e teste.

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
│   ├── grid.yaml             # 1ª rodada de tuning (7 trials)
│   └── grid_refine.yaml      # 2ª rodada, em torno da janela de 48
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
│   ├── model.py              # TCN/GRU causal + cabeça + parâmetros físicos
│   ├── train.py              # janelas, loop de treino, seleção por validação
│   ├── evaluate.py           # baseline OLS, métricas, artefatos
│   ├── plots.py              # curvas, previsto vs. medido, resíduos, sensibilidade
│   ├── tracking.py           # RunLogger (MLflow) e carregamento de runs
│   ├── testreport.py         # JUnit → summary.md/report.html + run no MLflow
│   └── cli.py                # prepare | train | tune | test
├── tests/
│   ├── conftest.py           # fixtures com dados sintéticos (sem dataset/MLflow)
│   ├── test_physics.py       # resíduo do balanço e penalidade de bounds
│   ├── test_data.py          # diferenças finitas e janelas sem vazamento
│   ├── test_model.py         # janela na entrada, derivada medida, determinismo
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

Variáveis úteis: `CONFIG`, `EPOCHS`, `GRID`, `GRID_EPOCHS`, `RUN_NAME`, `RUN_ID`,
`MLFLOW_URI`, `DATASET`. Exemplo da 2ª rodada de tuning:

```bash
make tune GRID=configs/grid_refine.yaml GRID_EPOCHS=120
```

Equivalente direto no CLI:

```bash
.venv/bin/python -m pinn_gray_box train  --config configs/base.yaml --epochs 150
.venv/bin/python -m pinn_gray_box tune   --grid configs/grid.yaml --epochs 120 --train-best
.venv/bin/python -m pinn_gray_box test   --run-id 69a712be700642259ecfa84fc54394ef
.venv/bin/python -m pinn_gray_box prepare --output data/processados/pinn_v1_dataset.parquet
```

Adicione `--no-mlflow` para rodar offline (nada é logado).

---

## Resultados da v0.5.0

Run final: `69a712be700642259ecfa84fc54394ef` (`best-tcn_w48_phys2`,
experimento `pinn_gray_box`, tag `version=v0.5.0`).

| Split | PINN RMSE | Baseline OLS RMSE | PINN viés |
|---|---|---|---|
| treino | 1,96 MW | 2,60 MW | −0,12 MW |
| validação | 2,32 MW | 3,63 MW | −0,41 MW |
| teste | 3,66 MW | 6,01 MW | −3,15 MW |

Parâmetros: `η_c(1150 °C) = 0,495`, `h_u = 1997 MJ/t`, `Q_0 = 8,76 MW`
(+1,41 MW/ano), inclinação implícita de pull = **4,03 GJ/t, dentro do envelope**
(3,6–6,6 GJ/t). RMSE do resíduo físico no teste: 1,98 MW com `dT/dt` medido.

A arquitetura nova melhora a validação (2,32 contra 2,53 MW da v0.1) e coloca a
inclinação dentro do envelope, mas o RMSE de teste sobe 0,26 MW: o teste é um
regime que o treino não vê (boosting ligado em 93,6% do teste contra 24,2% do
treino, pull médio 27% maior) e o modelo erra o nível em −3,15 MW. Análise
completa, grids e testes em
[`docs/treinamento_resultados.md`](docs/treinamento_resultados.md).

---

## Testes

```bash
make tests        # 42 casos, ~2 s
```

Os testes cobrem o sinal/unidades do resíduo físico, a **convergência de segunda
ordem** das diferenças finitas de `dT/dt`, a montagem das janelas (forma,
*stride*, alvo no último passo e **nenhuma janela atravessando splits**), o uso
do histórico pela previsão, a linearidade de `η_c(T)`, o determinismo do treino e
o envelope de inclinação de pull. Nada depende do dataset real ou do MLflow: as
fixtures montam uma janela sintética.

Os resultados ficam em dois lugares:

- **local** — `artifacts/test_reports/report.html` (abra no navegador),
  `summary.md`, `junit.xml` e `test_summary.json`;
- **MLflow** — um run com tag `stage=tests` no experimento `pinn_gray_box`,
  com as contagens em `tests_passed` / `tests_failed` / `tests_skipped` e os
  quatro arquivos em `tests/`.

Foi o teste de derivada da v0.1 que expôs um fator `t_std` aplicado duas vezes em
`C_p·dT/dt` (RMSE de teste caiu de 3,59 para 3,40 MW após a correção). Na v0.5 o
mesmo teste garante que a diferença finita central, agora usada no treino,
converge para a derivada analítica quando `dt` diminui.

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

A primeira execução (sem tags) publica a versão atual do `pyproject.toml`
(`v0.5.0`). Para conferir o que sairia antes de enviar:

```bash
python scripts/release.py
```

O push de volta para `main` usa o `GITHUB_TOKEN`; se a branch estiver protegida,
libere o push do `github-actions[bot]` (ou remova esse passo e deixe só a tag e a
release).

---

## MLflow e DVC

Cada run registra a configuração completa (incluindo `data/window_length`,
`model/backbone`, `physics/derivative`), as métricas por época (`loss_total`,
`loss_data`, `loss_physics`, `loss_bounds`, RMSE, `η_c`, `Q_0`,
`implied_pull_slope_gj_per_t` e `implied_slope_in_envelope`), o modelo com scaler,
checkpoint e os artefatos de avaliação em `evaluation/` (curvas de perda,
previsto vs. medido, resíduos, paridade, sensibilidade, `test_predictions.csv`
com `d_temp_dt_measured_k_per_h`, `identified_parameters.json` e
`run_summary.json`). Todos os runs carregam a tag `version=v0.5.0`.

O dataset processado é versionado pelo DVC (`pinn_v1_dataset.parquet.dvc`); os
dados brutos já estavam. `make data-push` publica novas versões no remote.

Para reproduzir um resultado do zero em outra máquina:

```bash
make setup && make dataset && make test RUN_ID=<id>
```
