# pinn_gray_box

**PINN gray-box** para o forno de vidro float (v0.7.0): uma rede neural pequena
que prevê a potência de gás natural (`Q̂_NG`) a partir de uma **janela temporal
de 24 h** de medições e é obrigada a respeitar o balanço diferencial de energia
do forno, derivado do artigo gray-box do projeto. A temperatura do banho entra
como **medição de termopar** — a derivada `dT/dt` vem de diferenças finitas sobre
a série, não de autodiferenciação. Treinos, métricas e artefatos ficam rastreados
no **MLflow**; os dados são versionados com **DVC**.

O objetivo não é acurácia máxima, e sim responder a uma pergunta: **uma rede
pequena com física explícita supera o gray-box estacionário e ainda entrega
parâmetros interpretáveis?** A resposta é sim. No teste do split fixo a PINN
reduz o RMSE em **42,6%** frente ao baseline linear (3,45 MW contra 6,01 MW) e a
inclinação implícita de pull sai em **4,04 GJ/t** — dentro do envelope do artigo
(3,6–6,6 GJ/t), contra 1,42 GJ/t do baseline e 3,41 GJ/t da versão 0.1.0.

A v0.7.0 adiciona a leitura que faltava: **validação walk-forward purgada** (4
folds) e **ensemble de sementes**. Nos folds o RMSE de generalização é **3,15 ±
1,41 MW**, o viés **−0,79 ± 2,89 MW** e o ganho sobre o baseline **24% (−37% a
+58%)** — ou seja, o −2,9 MW do split fixo é uma *draw*, e o ganho não é estável
trimestre a trimestre. As três mudanças de modelo testadas na v0.7.0
(descritores de regime, `C_p` identificado, seleção multiobjetivo) foram medidas
e **rejeitadas**; a receita publicada continua a da v0.6.0.

📄 Documentação: [`docs/relatorio_tecnico.md`](docs/relatorio_tecnico.md)
(relatório completo), [`docs/arquitetura.md`](docs/arquitetura.md) (como o modelo
é montado), [`docs/treinamento_resultados.md`](docs/treinamento_resultados.md)
(treinamento, grids, resultados e testes) e
[`docs/prompt_apresentacao.md`](docs/prompt_apresentacao.md) (briefing pronto
para gerar uma apresentação do projeto).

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

A v0.7.0 tem uma variante opcional que anexa três descritores de regime
(`boost_fraction`, `pull_relative`, `t_bath_relative_10k`, entrada `[48, 8]`); ela
foi medida e **não** melhorou o resultado, e está desligada em `configs/base.yaml`.

— e devolve apenas `Q̂_NG` para o último passo da janela. A física entra pelo
balanço diferencial, com o `dT_bath/dt` calculado por **diferenças finitas
centrais** sobre o termopar medido (K/h):

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ
```

com quatro parâmetros identificados junto com a rede:

- `η_c(T)` — eficiência de combustão, linear na temperatura do banho;
- `Q_0(t)` — perdas estruturais, com deriva linear no tempo;
- `h_u` — entalpia útil por tonelada de vidro;
- `η_el` — fração da energia de boosting que entra no banho (identificada desde
a v0.6.0; antes fixa em 1,0).

Perda total:

```
L = L_data + λ_physics · L_physics + λ_bounds · L_bounds
```

`L_data` ajusta `Q̂_NG`, `L_physics` é o resíduo quadrático do balanço e
`L_bounds` penaliza `η_c ∉ [0,30; 0,60]`, `h_u ∉ [1500; 3000]` MJ/t e
`η_el ∉ [0, 1]`. Como não há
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
│   ├── grid_refine.yaml      # 2ª rodada, em torno da janela de 48
│   ├── grid_bias.yaml        # 3ª rodada, η_el identificado (3 trials)
│   ├── grid_v07.yaml         # ablação da v0.7 (5 trials)
│   └── v06_equiv.yaml        # controle da ablação (receita v0.6 sob código v0.7)
├── data/
│   ├── brutos/               # dataset.csv e demais tags (DVC)
│   ├── processados/          # dataset_limpo_co2.parquet, pinn_v1_dataset.parquet (DVC)
│   └── ...                   # dicionários de tags, tarifas, reanálise
├── docs/
│   ├── relatorio_tecnico.md  # relatório completo (contexto, resultados, citações)
│   ├── arquitetura.md        # arquitetura do modelo
│   ├── treinamento_resultados.md
│   └── prompt_apresentacao.md # briefing para gerar uma apresentação do projeto
├── src/pinn_gray_box/
│   ├── config.py             # dataclasses + merge de overrides
│   ├── data.py               # limpeza, features físicas, scaler, split temporal
│   ├── physics.py            # resíduo do balanço e penalidade de bounds
│   ├── model.py              # TCN/GRU causal + cabeça + parâmetros físicos
│   ├── train.py              # janelas, loop de treino, seleção de checkpoint
│   ├── walkforward.py        # folds com origem expansiva + purga (v0.7)
│   ├── uncertainty.py        # quantis, cobertura, CRPS do ensemble (v0.7)
│   ├── evaluate.py           # baseline OLS, métricas, artefatos
│   ├── plots.py              # curvas, previsto vs. medido, resíduos, sensibilidade
│   ├── tracking.py           # RunLogger (MLflow) e carregamento de runs
│   ├── testreport.py         # JUnit → summary.md/report.html + run no MLflow
│   └── cli.py                # prepare | train | tune | test | walkforward | ensemble
├── tests/
│   ├── conftest.py           # fixtures com dados sintéticos (sem dataset/MLflow)
│   ├── test_physics.py       # resíduo do balanço e penalidade de bounds
│   ├── test_data.py          # diferenças finitas e janelas sem vazamento
│   ├── test_model.py         # janela na entrada, derivada medida, determinismo
│   ├── test_envelope.py      # inclinação implícita de pull e envelope 3,6–6,6
│   ├── test_walkforward.py   # folds, purga, expansão e resumo
│   ├── test_uncertainty.py   # cobertura, CRPS e resumo do ensemble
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
| `make walkforward` | valida em 4 folds walk-forward purgados e agrega as métricas |
| `make ensemble` | treina 5 sementes e reporta média, desvio, cobertura e CRPS |
| `make tests` | roda a suíte pytest e registra o relatório local + run no MLflow |
| `make test RUN_ID=...` | recarrega um run do MLflow e reavalia no split de teste |
| `make data-status` / `make data-push` | estado do DVC / envia novos artefatos |
| `make pipeline` | `setup` + `dataset` + `tune` |
| `make help` | lista todos os alvos |

Variáveis úteis: `CONFIG`, `EPOCHS`, `GRID`, `GRID_EPOCHS`, `WF_FOLDS`, `SEEDS`,
`RUN_NAME`, `RUN_ID`, `MLFLOW_URI`, `DATASET`. Exemplo da 2ª rodada de tuning:

```bash
make tune GRID=configs/grid_refine.yaml GRID_EPOCHS=120
```

Equivalente direto no CLI:

```bash
.venv/bin/python -m pinn_gray_box train  --config configs/base.yaml --epochs 150
.venv/bin/python -m pinn_gray_box tune   --grid configs/grid.yaml --epochs 120 --train-best
.venv/bin/python -m pinn_gray_box test   --run-id 84d25957090e47aea8dda559f69b90e2
.venv/bin/python -m pinn_gray_box walkforward --folds 4 --epochs 150
.venv/bin/python -m pinn_gray_box ensemble    --seeds 42,43,44,45,46 --epochs 150
.venv/bin/python -m pinn_gray_box prepare --output data/processados/pinn_v1_dataset.parquet
```

Adicione `--no-mlflow` para rodar offline (nada é logado).

---

## Resultados da v0.7.0

Run final: `84d25957090e47aea8dda559f69b90e2` (`pinn-v0.7.0`, experimento
`pinn_gray_box`, tag `version=v0.7.0`). Ele reproduz numericamente a receita da
v0.6.0, o que é intencional: as mudanças de modelo testadas na v0.7.0 não se
pagaram (ver abaixo).

### Split cronológico (comparável às versões anteriores)

| Split | PINN RMSE | Baseline OLS RMSE | PINN viés |
|---|---|---|---|
| treino | 1,96 MW | 2,60 MW | −0,09 MW |
| validação | 2,31 MW | 3,63 MW | −0,22 MW |
| teste | 3,45 MW | 6,01 MW | −2,92 MW |

Parâmetros: `η_c(1150 °C) = 0,495`, `h_u = 1997 MJ/t`, `Q_0 = 8,71 MW`
(+1,42 MW/ano), `η_el = 0,956`, inclinação implícita de pull = **4,04 GJ/t,
dentro do envelope** (3,6–6,6 GJ/t). RMSE de 1,91 MW no resíduo físico do teste.

### Walk-forward purgado (4 folds, 150 épocas)

| Protocolo | Test RMSE | Viés | Ganho vs baseline |
|---|---|---|---|
| split fixo | 3,45 MW | −2,92 MW | 42,6% |
| **walk-forward** | **3,15 ± 1,41 MW** | **−0,79 ± 2,89 MW** | **24,3%** (−37% a +58%) |

O viés de −2,9 MW do split fixo é uma *draw* de uma distribuição centrada em
−0,8 MW. A inclinação fica no envelope em todos os folds (3,68–4,15 GJ/t) e em
todos os membros do ensemble — é a propriedade mais estável do trabalho.

### Ensemble de 5 sementes

RMSE do ensemble 3,315 MW (membro médio 3,350), desvio preditivo 0,773 MW — mas
**cobertura de apenas 7,4%** para um intervalo nominal de 90%: a incerteza de
inicialização não representa o erro de regime. É uma média robusta, não uma barra
de erro. Duas das cinco sementes caem fora do envelope de inclinação.

### O que a v0.7.0 testou e rejeitou

| Mudança | Efeito medido | Veredito |
|---|---|---|
| Descritores de regime na entrada | val 2,31 → 2,50 MW; teste 3,45 → 3,67 MW | rejeitada |
| `C_p` identificado | moveu 3 MJ/K (0,2%), métricas idênticas | rejeitada |
| Seleção multiobjetivo | no-op (todos os checkpoints no envelope) | disponível, desligada |

Diagnóstico completo, grids, walk-forward e testes em
[`docs/treinamento_resultados.md`](docs/treinamento_resultados.md) §9; relatório
completo em [`docs/relatorio_tecnico.md`](docs/relatorio_tecnico.md).

---

## Testes

```bash
make tests        # 73 casos, ~2 s
```

Os testes cobrem o sinal/unidades do resíduo físico, a **convergência de segunda
ordem** das diferenças finitas de `dT/dt`, a montagem das janelas (forma,
*stride*, alvo no último passo e **nenhuma janela atravessando splits**), o uso
do histórico pela previsão, a linearidade de `η_c(T)`, o determinismo do treino,
o envelope de inclinação de pull, os **folds walk-forward** (purga, expansão,
disjunção) e a **aritmética do ensemble** (cobertura, CRPS, quantis). Nada depende do dataset real ou do MLflow: as
fixtures montam uma janela sintética.

Os resultados ficam em dois lugares:

- **local** — `artifacts/test_reports/report.html` (abra no navegador),
  `summary.md`, `junit.xml` e `test_summary.json`;
- **MLflow** — um run com tag `stage=tests` no experimento `pinn_gray_box`,
  com as contagens em `tests_passed` / `tests_failed` / `tests_skipped` e os
  quatro arquivos em `tests/`.

Foi o teste de derivada da v0.1 que expôs um fator `t_std` aplicado duas vezes em
`C_p·dT/dt` (RMSE de teste caiu de 3,59 para 3,40 MW após a correção). Da v0.5 em
diante o mesmo teste garante que a diferença finita central, agora usada no
treino, converge para a derivada analítica quando `dt` diminui.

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
(`v0.7.0`). Para conferir o que sairia antes de enviar:

```bash
python scripts/release.py
```

O push de volta para `main` usa o `GITHUB_TOKEN`; se a branch estiver protegida,
libere o push do `github-actions[bot]` (ou remova esse passo e deixe só a tag e a
release).

---

## MLflow e DVC

Cada run registra a configuração completa (incluindo `data/window_length`,
`data/regime_features`, `model/backbone`, `model/identify_cp`,
`physics/derivative`, limites de `η_c`/`h_u`/`η_el`/`C_p`, `train/selection`), as
métricas por época (`loss_total`, `loss_data`, `loss_physics`, `loss_bounds`,
RMSE, `η_c`, `Q_0`, `η_el`, `C_p`, `implied_pull_slope_gj_per_t`,
`implied_slope_in_envelope`, `selection_score`), o modelo com scaler, checkpoint
e os artefatos de avaliação em `evaluation/` (curvas de perda, previsto vs.
medido, resíduos, paridade, sensibilidade, `test_predictions.csv` com
`d_temp_dt_measured_k_per_h`, `pull_tph`, `p_b_mw`, `boost_on`,
`identified_parameters.json` e `run_summary.json`). Runs de walk-forward logam
`summary.json`/`folds.csv` em `reports/`; o ensemble loga
`test_ensemble.csv` (média, desvio, intervalo e cada semente). Todos os runs da
versão carregam a tag `version=v0.7.0`.

O dataset processado é versionado pelo DVC (`pinn_v1_dataset.parquet.dvc`); os
dados brutos já estavam. `make data-push` publica novas versões no remote.

Para reproduzir um resultado do zero em outra máquina:

```bash
make setup && make dataset && make test RUN_ID=<id>
```
