# Briefing para apresentação — PINN gray-box v0.7.0

Documento de transferência: tudo o que um agente precisa para montar uma
apresentação do projeto **sem** reler o código. Todos os números abaixo foram
extraídos dos runs listados no fim. Se um número não estiver aqui, não o invente:
marque como “a confirmar” ou consulte o relatório técnico.

---

## 1. Instrução para o agente

> Monte uma apresentação de **12 a 15 slides** sobre o projeto “PINN gray-box para
> previsão de consumo de gás natural em forno de vidro float”, em português do
> Brasil, para uma banca técnica mista (engenharia de processo + ciência de
> dados). Use os números e as ressalvas deste briefing literalmente: o projeto tem
> resultados positivos e negativos, e os negativos são parte da contribuição.
> Priorize clareza de unidades e honestidade estatística. Não transforme um
> resultado de um único período em promessa de ganho recorrente.

Entregáveis por slide: título curto, 3–5 bullets, 1 visual ou tabela. Fale em
`MW` para potência, `GJ/t` para consumo específico, `MJ/K` para capacidade
térmica e `MW/MW` para a inclinação `Q_NG ~ P_B`.

---

## 2. O problema em uma frase

Um forno de vidro float consome gás natural para manter ~1.100–1.200 °C; a
pergunta é **quanto gás será necessário** dado o pull de vidro, a temperatura do
banho e a potência elétrica de boosting — e **se um modelo híbrido pequeno
consegue prever melhor que o gray-box linear, entregando parâmetros físicos
interpretáveis**.

Por que importa: energia é o maior custo variável do forno; um erro sistemático de
1 MW por 24 h ≈ 24 MWh de gás por dia. Além disso, o modelo identifica a
inclinação de pull (`h_u/η_c`), que é um indicador de eficiência do forno.

---

## 3. Dados

| Item | Valor |
|---|---|
| Fonte | historiador da planta (CSV com 90 colunas de tags) |
| Período | 2022-11-01 a 2024-02-21, cadência de 30 min |
| Linhas brutas | 121.435 |
| Amostras modeláveis após limpeza | **16.275** |
| Alvo | potência de gás `Q_NG` (MW), calculada de vazão × PCS |
| Entradas | `t_hours`, pull (t/h), `P_B` (MW), `T_crown` (°C), `T_bath` (°C) |
| Contexto | janela causal de 48 amostras = **24 h** |
| Split | cronológico 70/15/15 com embargo de 3 h → 11.392 / 2.435 / 2.436 linhas |

Limpeza relevante: deduplicação temporal, filtros de plausibilidade (PCS
7.000–10.500 kcal/Nm³, pull 200–1.500 t/d, temperaturas 200–1.750 °C, `Q_NG ≥ 5
MW`), interpolação limitada a 2 h e mediana móvel de 5 amostras nas temperaturas.
A separação coroa/banho é feita por **tercis das medianas dos 22 termopares**
(critério do artigo, não um mapa sensor-a-sensor confirmado).

Assimetria de regime que domina o projeto: boosting ligado em **24,9 %** do treino,
**98,8 %** da validação e **94,5 %** do teste.

---

## 4. O modelo

Rede pequena (**9.063 parâmetros**) sobre janelas de 24 h, com o balanço
diferencial de energia como restrição:

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ
```

- `dT_bath/dt` vem de **diferenças finitas centrais sobre o termopar medido**
  (K/h, erro O(dt²)) — a rede não reconstrói temperatura (mudança da v0.5.0).
- Backbone **TCN causal** (3 blocos dilatados 1-2-4, 32 canais, kernel 3; campo
  receptivo 15 amostras) ou GRU (alternativa testada).
- Cabeça MLP tanh [32, 32] → `Q̂_NG` do último passo da janela.
- Perda: `L_data + 2·L_physics + 1·L_bounds`; bounds por penalidade ReLU.
- `C_p` fixo em **1.500 MJ/K** (prior do artigo).
- Parâmetros identificados: `η_c(T)` linear, `Q_0(t)` com deriva, `h_u` e
  `η_el` (eficiência do boosting, bounds [0, 1]).
- Treino: 150 épocas, AdamW, lr 1e-3 com cosine, `physics_lr_multiplier = 50`,
  batch 512, CPU (~1 min).
- Seleção de checkpoint por perda de **validação**; teste avaliado uma única vez.

### Resultado físico central

| Parâmetro | Valor |
|---|---|
| `η_c` a 1.150 °C | 0,495 |
| `dη_c/dT` | −0,0998 por 100 K |
| `h_u` | 1.997 MJ/t |
| `Q_0` inicial | 8,71 MW |
| deriva de `Q_0` | +1,42 MW/ano |
| `η_el` | 0,956 |
| **inclinação implícita `h_u/η_c`** | **4,04 GJ/t** |
| envelope de literatura | 3,6–6,6 GJ/t → **dentro** |
| inclinação do baseline OLS | 1,42 GJ/t → fora |

O baseline OLS é `Q_NG = 38,34 + 0,395·pull − 2,116·P_B` (treino).

---

## 5. Resultados

### 5.1 Split cronológico (run final v0.7.0 = receita v0.6.0)

| Split | PINN RMSE | MAE | Viés | MAPE | R² | Baseline RMSE | Resíduo físico |
|---|---|---|---|---|---|---|---|
| treino | 1,959 | 1,321 | −0,092 | 2,85 % | 0,741 | 2,603 | 1,721 |
| validação | 2,309 | 1,694 | −0,216 | 3,49 % | 0,364 | 3,626 | 1,720 |
| teste | **3,447** | 3,063 | **−2,918** | 5,62 % | −1,884 | 6,006 | 1,905 |

Ganho de RMSE no teste: **42,6 %**. R² negativo significa que a PINN ainda é pior
que prever a média do próprio teste — é o efeito do deslocamento de regime.

### 5.2 Walk-forward purgado (4 folds, 150 épocas) — a leitura principal

| Protocolo | Test RMSE | Viés | Ganho vs baseline | Inclinação |
|---|---|---|---|---|
| split fixo | 3,447 | −2,918 | 42,6 % | 4,036 |
| **walk-forward** | **3,150 ± 1,407** | **−0,790 ± 2,893** | **24,3 % (−37 a +58)** | 3,914 ± 0,191 |

Por fold: (RMSE; viés; ganho) = fold 0 (3,582; +2,563; +20,2 %), fold 1 (4,890;
−3,975; −37,1 %), fold 2 (1,639; +0,487; +56,0 %), fold 3 (2,487; −2,235;
+57,9 %).

Interpretação obrigatória: o −2,9 MW do split fixo é **uma draw**; a média é
−0,8 MW com desvio 2,9 MW, e o ganho sobre o OLS **pode ser negativo** num
trimestre. A inclinação fica no envelope em todos os folds (3,68–4,15 GJ/t).

### 5.3 Ensemble de 5 sementes

| Métrica | Valor |
|---|---|
| RMSE do ensemble | 3,315 MW |
| RMSE médio dos membros | 3,350 ± 0,606 |
| Viés | −2,739 MW |
| Desvio preditivo médio | 0,773 MW |
| Cobertura do intervalo 90 % | **7,4 %** |
| CRPS | 2,574 MW |
| Correlação \|erro\| × desvio | 0,39 |
| `η_el` entre sementes | 0,939 ± 0,065 |
| inclinação entre sementes | 3,751 ± 0,251 (2 de 5 fora do envelope) |

O ensemble melhora a predição pontual e serve para priorizar revisão, mas **não é
intervalo de confiança**: o erro de regime é 4× o espalhamento entre sementes.

---

## 6. Resultados negativos (apresentar, não esconder)

| Item testado | O que se esperava | O que aconteceu |
|---|---|---|
| Descritores de regime na entrada (`boost_fraction`, `pull_relative`, `t_bath_relative_10k`) | tornar o nível identificável | val 2,309 → 2,502; teste 3,447 → 3,672; WF 3,150 → 3,693 MW. Como canais constantes, o TCN quase não os usa |
| `C_p` identificado (bounds [1200, 1800]) | fechar o balanço | moveu 3 MJ/K (0,2 %); métricas idênticas; confundível com `Q_0` |
| Seleção multiobjetivo (RMSE + 0,5 MW fora do envelope) | evitar checkpoints implausíveis | no-op: todos os checkpoints já estão no envelope |
| Viés de regime por modelagem | eliminar o −2,9 MW | a relação `Q_NG ~ P_B` muda de −3,28 (val) para +0,96 (teste); exigiria `η_el < 0`, fora do físico |

Mensagem: **o passo que melhorou a leitura foi o protocolo (walk-forward), não o
modelo**. As três mudanças de modelo ficaram implementadas, testadas e desligadas.

---

## 7. Evolução das versões (para um slide de linha do tempo)

| Versão | Mudança | Teste RMSE | Val RMSE | Viés teste |
|---|---|---|---|---|
| v0.1.0 | MLP ponto a ponto; `T_bath` previsto; `dT/dt` por autograd | 3,403 | 2,528 | −2,833 |
| v0.5.0 | janela 24 h, TCN, `dT/dt` medido | 3,662 | 2,315 | −3,153 |
| v0.6.0 | `η_el` identificado (0,956) | 3,447 | 2,309 | −2,918 |
| v0.7.0 | walk-forward + ensemble; 3 mudanças rejeitadas | 3,447 (split) / 3,150 ± 1,407 (WF) | 2,309 | −2,918 / −0,790 ± 2,893 (WF) |

Observação: o RMSE físico não é comparável entre v0.1 e v0.5+, porque a derivada
mudou de autograd (temperatura prevista) para medição.

---

## 8. Metodologia e reprodutibilidade

- **MLflow** (Postgres + S3/MinIO): cada run loga config completa, métricas por
  época, parâmetros identificados, modelo+scaler e artefatos.
- **DVC** para dados brutos e processados; `make setup` = `uv sync` + `dvc pull`.
- **73 testes** (`make tests`, ~2 s), cobrindo: derivada (convergência
  quadrática), janelas sem vazamento, física (sinais/unidades/bounds),
  determinismo, envelope, folds walk-forward e aritmética do ensemble.
- Reprodutibilidade: seed controla inicialização e ordem dos batches; treino de
  150 épocas reproduz o run final. Validação por recarga do checkpoint local:
  3,4357 MW contra 3,4467 MW do treino (0,3 %).
- Limitação operacional: a recarga via MLflow (`make test RUN_ID=...`) travou
  neste ambiente ao baixar o artefato do modelo; a validação foi feita pelo
  `model.pt` local.

---

## 9. Limitações para o slide de “o que não sabemos”

1. O split fixo superestima a estabilidade: 42,6 % de ganho é um período, não uma
   expectativa.
2. `C_p` não é identificável com estes dados; o balanço não está completamente
   fechado.
3. `η_el = 0,956` é limite superior imposto pelos dados, não eficiência medida.
4. A incerteza do ensemble é subcalibrada (cobertura 7,4 % para 90 % nominal).
5. O regime é assimétrico mesmo no walk-forward (treino do fold 0: 10,3 % em
   boosting; teste: 95,5 %).
6. Bandas de termopar por tercis assumem ordenação estável dos sensores.
7. O modelo prevê o instante seguinte; uso operacional exige horizonte multi-step.

---

## 10. Estrutura de slides sugerida

1. **Título** — PINN gray-box para consumo de gás em forno float; uma linha com o
   resultado principal (inclinação dentro do envelope, 4,04 GJ/t).
2. **Problema e custo** — energia como custo variável; 1 MW ≈ 24 MWh/dia.
3. **Pergunta de pesquisa** — rede pequena + física explícita supera o gray-box
   linear e entrega parâmetros?
4. **Dados** — 16.275 amostras, 24 h de contexto, assimetria de boosting
   (24,9 % treino vs 94,5 % teste).
5. **Balanço de energia** — a equação, com `dT/dt` medido e o que cada termo é.
6. **Arquitetura** — TCN causal 9.063 parâmetros, perdas e bounds.
7. **Como avaliamos** — split cronológico + walk-forward purgado (purgar 3 h,
   scaler por fold).
8. **Resultado principal (split)** — tabela 1,96 / 2,31 / 3,45; ganho 42,6 %.
9. **Parâmetros identificados** — η_c, h_u, Q_0, η_el e a inclinação 4,04 GJ/t no
   envelope (vs 1,42 do OLS).
10. **Walk-forward** — 3,15 ± 1,41 MW; viés −0,79 ± 2,89; ganho −37 a +58 %.
11. **O que não funcionou** — tabela dos 3 itens rejeitados + viés de regime.
12. **Incerteza** — ensemble: média robusta, cobertura 7,4 %, não é IC.
13. **Limitações** — 5 bullets do §9.
14. **Próximos passos** — conformal prediction, regime na cabeça, multi-step,
    treino mínimo maior, experimento dedicado para `C_p`.
15. **Fechamento** — 3 mensagens: física restringe e entrega parâmetros; protocolo
    importa mais que parâmetro; resultados negativos foram medidos e descartados.

---

## 11. Visuais disponíveis (usar estes arquivos)

Todos em `artifacts/runs/84d25957090e47aea8dda559f69b90e2/evaluation/`:

| Arquivo | O que mostra | Slide sugerido |
|---|---|---|
| `loss_curves.png` | convergência de `L_data`, `L_physics`, `L_bounds` e validação | 6 |
| `prediction_vs_measured_test.png` | série prevista vs. medida no teste | 8 |
| `residuals_test.png` | distribuição do resíduo (cauda de subestimação) | 8 ou 11 |
| `parity_test.png` | paridade previsto × medido | 8 |
| `physical_parameters_sensitivity.png` | `η_c(T)` e `Q_0(t)` identificados | 9 |

Walk-forward: `artifacts/runs/walkforward/wf-v06_equiv/folds.csv` (tabela),
`summary.json`. Ensemble: `artifacts/runs/9855337210f74f5f8a95357f922c5d49/ensemble/test_ensemble.csv`
(série com média, desvio e intervalo) e `ensemble_summary.json`.

Se o gerador de slides precisar de gráficos novos: dá para plotar
`q_measured_mw`, `q_ensemble_mean_mw`, `q_lo90_mw`, `q_hi90_mw` do CSV do ensemble
e os 4 pontos de RMSE/viés por fold do `folds.csv`.

---

## 12. Números que NÃO podem ser afirmados

- “A PINN ganha 42,6 % do OLS” como expectativa geral — é um período; no
  walk-forward a média é 24,3 % e há folds negativos.
- “O intervalo de 90 % cobre 90 %” — cobre 7,4 %.
- “`η_el` foi medido em 0,956” — é limite superior/estimativa pontual.
- “`C_p` foi identificado” — foi tentado e rejeitado.
- “O viés foi corrigido” — foi diagnosticado; o walk-forward mostrou que o número
  do split fixo era uma draw.
- “A inclinação está sempre no envelope” — está nos folds e no run final, mas 2 de
  5 sementes do ensemble caem fora (3,41 e 3,59 GJ/t).

---

## 13. Referências internas e runs

| O que | Onde |
|---|---|
| Relatório completo | `docs/relatorio_tecnico.md` |
| Arquitetura e decisões | `docs/arquitetura.md` |
| Treinamento, grids, walk-forward, ensemble | `docs/treinamento_resultados.md` §9 |
| Run final v0.7.0 | `84d25957090e47aea8dda559f69b90e2` |
| Walk-forward (receita publicada) | `0016521a5de0449ea0c50bde8004606e` |
| Ensemble 5 sementes | `9855337210f74f5f8a95357f922c5d49` |
| Ablação (pai) | `12e15b3972684258b3a1e7171da6f822` |
| Suíte de testes | `faf75f02767f45418caed1dbecf9d308` |
| Config final | `configs/base.yaml` |
| Ablação | `configs/grid_v07.yaml`, `configs/v06_equiv.yaml` |
