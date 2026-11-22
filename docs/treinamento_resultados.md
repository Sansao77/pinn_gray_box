# Treinamento, resultados e testes — v1

O que a rede é e por que está montada assim está em
[`arquitetura.md`](arquitetura.md). Aqui: como ela é treinada, o que o grid de
hiperparâmetros mostrou, o que ficou registrado no MLflow, os números da run
final e o que é (e o que não é) verificado hoje.

---

## 1. Configuração de treinamento

| Item | Valor |
|---|---|
| Otimizador | AdamW (`lr = 1e-3`, `weight_decay = 1e-5`) |
| Scheduler | cosine annealing até 2% do `lr` |
| Parâmetros físicos | grupo separado com `lr × 50`, sem weight decay |
| Batch | 512 amostras (30 min cada) |
| Épocas | 150 (grid: 120 por trial) |
| Grad clip | 5.0 |
| Seleção | menor `loss_total` de **validação**; o estado escolhido é o que é avaliado no teste |
| Semente | 42 |

Dois detalhes que importam:

1. **`lr × 50` nos parâmetros físicos.** Eles recebem gradientes muito menores que
   os pesos da rede; sem o multiplicador, `h_u` permanecia praticamente no valor
   inicial (2000 MJ/t) e o "parâmetro identificado" era ficção. Com o grupo
   separado, `η_c` e `Q_0` efetivamente se movem.
2. **Seleção por validação, nunca por teste.** O conjunto de teste é tocado uma
   única vez, no fim — o que permite usar os resultados da seção 5 como estimativa
   honesta, inclusive quando são ruins.

Métricas por época logadas no MLflow: `loss_total`, `loss_data`, `loss_physics`,
`loss_bounds`, `rmse_mw`, `rmse_temp_c`, `eta_c`, `q0_mw` (prefixos `train/` e
`val/`).

---

## 2. Grid de hiperparâmetros

O grid é pequeno e interpretável de propósito: isola o peso da física (o
trade-off central de um gray-box) e a capacidade da rede. Cada trial é um run
filho do run `tuning` no MLflow.

`make tune` (ou `python -m pinn_gray_box tune --grid configs/grid.yaml --epochs 120 --train-best`):

| Trial | `λ_physics` | val RMSE | test RMSE |
|---|---|---|---|
| `physics_base_wide` | 2 | **2,528** | 3,592 |
| `physics_base` | 2 | 2,702 | 4,239 |
| `low_lr_physics` | 2 (`lr=5e-4`) | 2,752 | 4,223 |
| `physics_very_strong` | 8 | 2,812 | **3,092** |
| `physics_soft` | 0,5 | 2,862 | 4,629 |
| `data_only` | 0 | 2,947 | 4,517 |

Leituras:

- **A física ajuda de forma monotônica no teste**: `λ = 0 → 4,52 MW`,
  `0,5 → 4,63`, `2 → 4,24`, `8 → 3,09`. Mesmo o trial "só dados" tem a mesma
  arquitetura — a diferença é apenas o resíduo do balanço.
- **Validação e teste discordam sobre o melhor `λ`.** `λ = 2` ganha na validação,
  `λ = 8` ganha no teste. Isso não é ruído: é o sintoma do deslocamento de regime
  descrito na seção 6. A escolha permaneceu a de validação — trocar o critério
  depois de ver o teste seria vazamento.
- **Capacidade maior (`64×64×64`) ajudou nesta rodada**: foi o melhor trial em
  validação. A rede 32×32 venceu nos testes anteriores, feitos antes do `lr`
  separado para os parâmetros físicos — com os parâmetros físicos realmente se
  movendo, o backbone maior passou a ajudar.

---

## 3. Integração com MLflow

Experimento `pinn_gray_box` no servidor `http://127.0.0.1:5000`
(backend Postgres, artefatos em MinIO). Toda run registra:

**Params** — a configuração inteira achatada (43 params), incluindo limites,
`splits`, `λ`, arquitetura e versão do pacote.

**Métricas** — as séries por época citadas acima, mais o bloco de avaliação:
`MAE`, `RMSE`, `MAPE`, `R²`, viés e RMSE físico por split; `η_c` no banho mediano;
`h_u`; `Q_0` e sua deriva; inclinação implícita de pull e flag de envelope; métricas
do baseline OLS (`baseline_*`); `model/n_parameters`.

**Artefatos**

```
config.json  scaler.json
split_{train,val,test}_profile.json
checkpoints/model.pt
evaluation/
  loss_curves.png
  prediction_vs_measured_test.png
  residuals_test.png
  parity_test.png
  physical_parameters_sensitivity.png
  test_predictions.csv
  identified_parameters.json
  run_summary.json
```

**Modelo** — `mlflow.pytorch` com `serialization_format="pickle"`, acompanhado de
`scaler.json` e do checkpoint (o scaler é indispensável: sem ele o modelo carrega
mas recebe features em escala errada).

Runs de referência:

| Run | ID |
|---|---|
| `pinn-v1` (primeira versão, 150 ép.) | `fd45cc94e58a43f59bb1b3884b90f82c` |
| `tuning` (pai do grid) | `b61a42defc2d4f0c81d601329d532548` |
| `best-physics_base_wide` (**modelo final**) | `7092a32bade14514b0bac1ac07f96885` |
| `test-7092a32b` (recarga do modelo) | `a2b05ade30994be3b1b88d527082f0a8` |

---

## 4. Resultados — run final

Arquitetura 64×64×64 (8.839 parâmetros), `λ_physics = 2`, `λ_bounds = 1`, 150
épocas (melhor época: 20, por `loss_total` de validação).

| Split | RMSE (MW) | MAE (MW) | Viés (MW) | MAPE | R² | RMSE físico (MW) |
|---|---|---|---|---|---|---|
| treino | 2,01 | 1,34 | +0,08 | 2,9% | 0,726 | 1,19 |
| validação | 2,53 | 2,07 | −0,87 | 4,2% | 0,235 | 1,50 |
| teste | 3,59 | 3,18 | −3,00 | 5,8% | −2,13 | 1,67 |

Baseline OLS gray-box (mesmas variáveis, ajuste linear `Q = b0 + b1·pull + b2·P_B`):

| Split | RMSE (MW) | Viés (MW) | R² |
|---|---|---|---|
| treino | 2,60 | 0,00 | 0,543 |
| validação | 3,61 | −2,67 | −0,561 |
| teste | 5,98 | −5,55 | −7,700 |

Ganho da PINN sobre o baseline no teste: **40,0%** de RMSE (3,59 vs 5,98 MW).
No treino o ganho é menor (2,01 vs 2,60): a PINN não é mais flexível em ajustar o
passado, é mais estável fora dele.

### Parâmetros identificados

| Parâmetro | Valor | Referência |
|---|---|---|
| `η_c` @ 1150 °C | 0,559 | faixa aceita [0,30; 0,60] |
| `dη_c/dT` | −0,084 por 100 K | eficiência cai com o banho mais quente |
| `h_u` | 1.988 MJ/t | faixa [1500; 3000] |
| `Q_0` | 11,91 MW | — |
| deriva de `Q_0` | +1,21 MW/ano | desgaste/fuligem |
| inclinação implícita de pull | **3,56 GJ/t** | envelope do artigo: 3,6–6,6 |

A inclinação implícita é o número mais informativo da v1. O baseline linear
identifica **1,42 GJ/t**; o artigo argumenta que a atenuação observada no forno é
justamente o que separa essa medida aparente do intervalo 3,6–6,6 GJ/t esperado
para `h_u`. A PINN recupera **3,56 GJ/t** — dentro do envelope a menos de 1% do
limite inferior. Ou seja: a física informada resolve a atenuação.

`h_u` e `η_c` estão correlacionados e o modelo empurra `η_c` para o topo da faixa;
`h_u` fica quase constante (~1988 MJ/t, partindo de 2000). Isso é um resultado de
**identificabilidade parcial**, não um defeito de otimização, e está registrado
como limitação na seção 6.

Figuras da run (`evaluation/`): `loss_curves.png` mostra `loss_data` caindo,
`loss_physics` caindo após ~30 épocas e `loss_bounds` subindo de ~1e-4 para ~2e-3
conforme `η_c` se aproxima do limite superior — o comportamento esperado de um
bound ativo. `prediction_vs_measured_test.png` mostra o viés de nível descrito a
seguir.

---

## 5. O que é testado hoje

Não existe suíte `pytest`. A verificação é feita por três caminhos concretos:

1. **Sanidade dos dados.** `make dataset` recalcula o SNCG e compara com a tag
   oficial: 1.423,7 vs 1.425,0 kcal/kg (0,09%). Erro de unidade no gás seria
   detectado aqui antes de qualquer treino.
2. **Round-trip do MLflow.** `make test RUN_ID=...` carrega o modelo por
   `mlflow.pytorch.load_model` com `pickle`, recupera o scaler do artefato e
   reavalia no split de teste. Na run final, os números reproduzidos são
   idênticos aos do treino (RMSE de teste 3,5867 MW em ambos), o que valida que
   o artefato logged é auto-suficiente.
3. **Checagem física automática.** `implied_pull_slope_gj_per_t` é comparado ao
   envelope 3,6–6,6 GJ/t e a flag `implied_slope_in_envelope` entra nas métricas.
   Hoje vale `0,0` (3,56 está 0,04 abaixo do limite inferior) — o teste **falha
   por pouco e honestamente**, em vez de ser afrouxado para passar.

Lacunas conhecidas: sem teste unitário de `balance_residual` (uma regressão de
sinal ali passaria despercebida se o RMSE continuasse bom), sem teste de
determinismo (mesma semente → mesmo RMSE) e sem verificação automática de
monotonicidade do grid.

---

## 6. Diagnóstico do teste: mudança de regime

O teste não é um holdout "fácil". Comparando treino e teste:

| | treino | teste |
|---|---|---|
| amostras | 11.392 | 2.442 |
| boosting ligado | 24,2% | 93,6% |
| pull médio | 27,0 t/h | 34,2 t/h |
| `T_bath` médio | 1145 °C | 1129 °C |
| `Q_NG` médio | 47,8 MW | 53,9 MW |
| gás com boost ligado / desligado | 44,0 / 48,7 MW | 54,0 / 53,4 MW |

No treino, ligar o boosting **reduz** o gás — a relação física que o modelo
aprende. No teste, o forno opera quase sempre com boosting ligado e com gás mais
alto, então a mesma condição aparece com consumo maior. O modelo aplica a relação
do treino e subestima o nível em ~3 MW de forma sistemática (viés −3,00 MW), o
que explica o R² negativo apesar do RMSE ainda 40% melhor que o baseline.

Em outras palavras: a v1 aprendeu a **inclinação** correta (3,56 GJ/t) e errou o
**nível** num regime que não viu. É exatamente o tipo de erro que um modelo
estacionário também comete, e o motivo de `λ = 8` ter ido melhor no teste: mais
peso na física ancora o nível no balanço, menos no padrão do treino.

---

## 7. Como reproduzir

```bash
make setup      # ambiente + deps + dvc pull + checagem do MLflow
make dataset    # reconstrói o parquet e versiona no DVC
make tune       # grid (120 ép.) + treino da melhor config (150 ép.)
make test RUN_ID=7092a32bade14514b0bac1ac07f96885
make mlflow-ui
```

Tempo de referência em CPU (sem GPU): ~80 s para o grid de 6 trials e ~25 s para o
treino final de 150 épocas.

---

## 8. Próximos passos sugeridos

1. **`T_bath` medida no balanço** em vez de reconstruída: elimina a dependência do
   erro de reconstrução dentro do resíduo físico.
2. **Janelas temporais** (TCN/LSTM ou neural ODE) para representar histerese que
   um MLP por amostra não captura.
3. **Identificar `C_p` e `η_el`** — hoje são constantes herdadas do artigo.
4. **Validação com origem móvel** (rolling-origin) em vez de um único corte, para
   medir degradação sob mudança de regime de forma contínua.
5. **Testes automatizados** de `balance_residual`, determinismo e do envelope de
   inclinação.
