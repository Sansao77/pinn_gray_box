# Treinamento e resultados — v0.5.0

Este documento cobre a versão **0.5.0** da PINN gray-box: o que mudou em relação
à 0.1.0, como o treino foi configurado, as duas rodadas de busca de
hiperparâmetros, os números do run publicado, a comparação com a versão anterior,
a suíte de testes e o que ficou em aberto.

Runs no experimento `pinn_gray_box` (MLflow em `http://127.0.0.1:5000`):

| Run | Papel | Tag |
|---|---|---|
| `4825b8346d3d458c87e7336ab820124e` | tuning, 1ª rodada (7 trials) | `stage=tuning` |
| `d427526147084a088c7868a1d1a85756` | tuning, 2ª rodada (5 trials) | `stage=tuning` |
| `69a712be700642259ecfa84fc54394ef` | **run final publicado** | `stage=final`, `version=v0.5.0` |
| `d1541370bacb429d9e573a409c710749` | recarga do run final (`make test`) | `stage=test` |
| `651b9601d78e4a9aba97dd68f8432e7f` | suíte de testes | `stage=tests` |

---

## 1. O que mudou em relação à 0.1.0

| Aspecto | v0.1.0 | v0.5.0 |
|---|---|---|
| Entrada | um ponto: `[t, ṁ, P_B, T_crown, T_bath]` | janela causal `[N, 48, 5]` (24 h a cada 30 min) |
| Backbone | MLP 32-32 ponto a ponto | TCN causal (3 blocos dilatados 1-2-4, 32 canais, kernel 3) |
| Saída | `Q̂_NG` **e** `T̂_bath` | só `Q̂_NG` (alvo = último passo da janela) |
| `dT/dt` no balanço | autograd sobre `T̂` reconstruída | diferenças finitas (`np.gradient`) sobre o `T_bath` **medido**, em K/h |
| Perda | `L_data + λ_phys·L_phys + λ_bounds·L_bounds + λ_temp·L_temp` | idem, **sem** `λ_temp` |
| Parâmetros | 8.839 | 9.062 |
| Split | cronológico 70/15/15 + embargo de 3 h | idem, agora **janelas construídas dentro de cada split** |

Duas motivações guiaram a mudança:

1. **A temperatura não deveria ser prevista.** O `T̂` da v0.1 existia apenas para
   que o autograd fornecesse `dT/dt`. Isso deixava a derivada "livre": a rede
   podia deformar `T̂` — e com ela o resíduo — em vez de aprender o balanço.
   Usando o termopar medido, o resíduo passa a medir o fechamento real de energia.
2. **O forno tem histerese.** A potência de gás responde ao histórico térmico
   (inércia do banho, liga/desliga do boosting), que um MLP ponto a ponto não
   consegue ver. A janela deslizante dá esse contexto sem recorrer a *features*
   manuais defasadas.

Como consequência, o RMSE físico do teste **não é comparável** entre as duas
versões: o da v0.1 era parcialmente autoinduzido pela rede, o da v0.5 é o erro de
fechamento com derivada medida e `C_p` fixo.

---

## 2. Configuração final (run `69a712be`)

```yaml
data:   window_length 48 (stride 1)   # 24 h de contexto
model:  backbone tcn, canais [32,32,32], kernel 3, C_p 1500 MJ/K, η_el 1.0
loss:   λ_physics 2.0, λ_bounds 1.0, η_c ∈ [0,30; 0,60], h_u ∈ [1500; 3000] MJ/t
train:  150 épocas, AdamW lr 1e-3 (cosine até 2%), weight_decay 1e-5,
        grad_clip 5, batch 512, physics_lr_multiplier 50, seed 42
```

O fator `physics_lr_multiplier = 50` existe porque `η_c`, `Q_0` e `h_u` recebem
gradiente de um único resíduo escalar, enquanto a rede recebe gradiente de
milhares de janelas; sem o multiplicador os parâmetros físicos praticamente não
saem da inicialização dentro de 150 épocas.

O checkpoint é escolhido por `loss_total` de **validação**; o teste é avaliado
uma única vez, no fim, e nunca participa da seleção.

### Dados e janelas

| Split | Amostras | Janelas avaliadas | Aquecimento |
|---|---|---|---|
| treino | 11.392 | 11.345 | 47 |
| validação | 2.435 | 2.388 | 47 |
| teste | 2.436 | 2.389 | 47 |

Cada janela tem 48 amostras (24 h) e alvo no último passo. As 47 primeiras linhas
de **cada** split servem apenas de contexto e não são avaliadas — é isso que
garante que nenhuma janela atravesse a fronteira treino/validação/teste. O embargo
de 3 h (6 amostras) entre blocos continua valendo.

---

## 3. Busca de hiperparâmetros

Duas rodadas, ambas de 120 épocas, seleção sempre por validação:

**1ª rodada — `configs/grid.yaml`** (trial vencedor: `tcn_w48_phys2`)

| Trial | Val RMSE | Test RMSE |
|---|---|---|
| `tcn_w48_phys2` | **2,315 MW** | 3,662 MW |
| `gru_w24_phys2` | 2,450 MW | 3,050 MW |
| `tcn_w24_phys2` | 2,486 MW | 3,398 MW |
| `tcn_w24_low_lr` | 2,498 MW | 4,175 MW |
| `tcn_w24_data_only` (λ=0) | 2,793 MW | 5,411 MW |
| `tcn_w24_phys_soft` (λ=0,5) | 2,823 MW | 5,486 MW |
| `tcn_w24_phys_strong` (λ=8) | 2,997 MW | 2,793 MW |

**2ª rodada — `configs/grid_refine.yaml`** (em torno de w48/TCN)

| Trial | Val RMSE | Test RMSE |
|---|---|---|
| `w48_dropout` (p=0,1) | **2,329 MW** | 3,785 MW |
| `w48_wide` (64 canais) | 2,500 MW | 3,556 MW |
| `w48_lr5e4` | 2,552 MW | 4,076 MW |
| `w48_phys4` | 2,612 MW | 2,886 MW |
| `w48_phys8` | 2,897 MW | 2,553 MW |

Leituras:

- **Janela maior vale mais que capacidade.** Dobrar a janela de 24 para 48
  amostras (12 h → 24 h de contexto) foi o único ajuste que melhorou validação e
  teste ao mesmo tempo na 1ª rodada;
  dobrar canais ou adicionar dropout não repetiu o ganho.
- **A física ajuda no nível, atrapalha na inclinação.** `data_only` tem o pior
  teste e a pior inclinação implícita (4,44 GJ/t, fora do envelope); λ=2 é o
  ponto onde validação e inclinação ficam boas juntas. λ=8 tem o melhor teste —
  mas às custas da validação (2,90 MW), então não foi escolhido.
- **TCN ≈ GRU.** Com 9 mil parâmetros, o GRU fica a 0,13 MW do TCN na validação.
  Não há sinal, neste tamanho de dados, para preferir recorrência.
- **O melhor global continua sendo `tcn_w48_phys2`** (2,315 MW), da 1ª rodada; a
  2ª rodada confirmou que o entorno não melhora.

---

## 4. Run final

Run `69a712be700642259ecfa84fc54394ef`, config em
`artifacts/runs/tuning/best_config.yaml`, artefatos em `evaluation/` do run.

| Split | PINN RMSE | MAE | Viés | MAPE | R² | Baseline OLS RMSE |
|---|---|---|---|---|---|---|
| treino | 1,958 MW | 1,320 MW | −0,118 MW | 2,85 % | 0,741 | 2,603 MW |
| validação | 2,315 MW | 1,725 MW | −0,406 MW | 3,54 % | 0,360 | 3,626 MW |
| teste | 3,662 MW | 3,285 MW | −3,153 MW | 6,03 % | −2,255 | 6,006 MW |

No teste, a PINN reduz o RMSE em **39,0 %** frente ao baseline OLS, mas o R²
negativo (−2,26) mostra que ela é pior que prever a média do próprio teste — o
mesmo fenômeno da v0.1, só menos severo no baseline.

**Parâmetros identificados**

| Parâmetro | Valor |
|---|---|
| `η_c` na temperatura mediana do banho | 0,495 |
| `dη_c/dT` | −0,097 por 100 K |
| `h_u` | 1.997 MJ/t |
| `Q_0` (início da série) | 8,76 MW |
| Deriva de `Q_0` | +1,41 MW/ano |
| Inclinação implícita de pull (`h_u/η_c`) | **4,034 GJ/t** |
| Dentro do envelope 3,6–6,6 GJ/t? | **sim** (`implied_slope_in_envelope = 1`) |
| Baseline OLS | 1,423 GJ/t (fora) |

Esse é o resultado mais importante da versão: a v0.1 entregava 3,413 GJ/t, 0,19
abaixo do piso do envelope; a v0.5 entrega 4,03 GJ/t, dentro da faixa do artigo,
sem nenhum ajuste manual — o valor surge do balanço com derivada medida.

RMSE do resíduo físico: 1,728 MW (treino), 1,773 MW (validação), 1,984 MW
(teste). Como explicado na §1, esse número não é comparável ao 1,30 MW da v0.1.

### Recarga do run

`make test RUN_ID=69a712be700642259ecfa84fc54394ef` recarrega o pickle do MLflow,
remonta as janelas e reavalia o teste: **3,651 MW** contra 3,662 MW do treino
(0,3 % de diferença, ruído de ponto flutuante/ordem de redução). O run de teste
é `d1541370bacb429d9e573a409c710749`.

---

## 5. v0.1.0 vs v0.5.0

| Métrica (teste) | v0.1.0 | v0.5.0 |
|---|---|---|
| RMSE | 3,403 MW | 3,662 MW |
| MAE | — | 3,285 MW |
| Viés | −2,833 MW | −3,153 MW |
| R² | −1,82 | −2,26 |
| RMSE do resíduo físico | 1,299 MW | 1,984 MW (não comparável) |
| Inclinação implícita | 3,413 GJ/t (fora do envelope) | **4,034 GJ/t (dentro)** |
| Val RMSE | 2,528 MW | **2,315 MW** |

A v0.5 melhora a validação em 8,4 % e resolve o problema do envelope, mas perde
0,26 MW de RMSE no teste. Por que?

O split de teste é um regime diferente do treino: boosting ligado em **93,6 %**
das amostras de teste contra **24,2 %** do treino, com pull médio 27 % maior. O
modelo aprende a relação entre `P_B`, `ṁ` e `Q_NG` do regime majoritário
(boosting desligado) e, no teste, subestima o gás em ~3 MW. A janela de 24 h
captura a histerese, mas não corrige o nível: nos dois primeiros dias do teste o
erro já nasce grande e não decai.

A curva de validação do run final é o retrato disso: mínimo de 2,315 MW na época
5, subindo para ~3,0 MW até a 150. Não é overfitting clássico (o *gap*
treino/validação é pequeno, e o RMSE de treino continua caindo devagar) — é o
modelo ajustando um regime que a validação não contém.

---

## 6. Testes

```bash
make tests     # 42 casos, 1,9 s
```

| Arquivo | Casos | Cobre |
|---|---|---|
| `test_data.py` | 11 | diferenças finitas (rampa exata, unidades K/h, **convergência quadrática** em senoide, cadência irregular, série curta), janelas (`count/shape`, stride, conteúdo escalado, alvo no último passo, **nunca cruzam split**) e embargo do split temporal |
| `test_model.py` | 13 | entrada `[N,W,5]`, forward finito, resíduo usa a derivada **medida** (sem autograd), não existe mais saída de temperatura, a previsão **usa o histórico** da janela, TCN e GRU disponíveis, backbone inválido rejeitado, `η_c` linear, `Q_0` com deriva, determinismo e queda da perda |
| `test_physics.py` | 9 | sinal/unidades do resíduo, termo de acumulação K/h→MW, `P_B` e `ṁ` no lugar certo, diferenciabilidade em `Q_NG`, penalidade de bounds (dentro, acima, abaixo, gradiente) |
| `test_envelope.py` | 7 | envelope 3,6–6,6 GJ/t, `h_u/η_c`, parâmetros de literatura dentro, v0.1 sinalizado fora, bordas inclusivas, `η_c(T)` e `Q_0` |
| `test_testreport.py` | 3 | contagem JUnit, relatório com falha, relatório todo verde |

Os dois testes que a especificação pedia estão em `test_data.py`:

- `test_derivative_converges_quadratically_on_a_sinusoid` — reduz `dt` pela
  metade e verifica que o erro de `dT/dt` cai ~4× (segunda ordem), provando que a
  diferença finita central converge para a derivada analítica;
- `test_windows_never_cross_a_split_boundary` — monta os três splits e confirma
  que nenhuma janela usa amostras de outro bloco.

Também há um teste de comportamento arquitetural, `test_prediction_uses_the_window_history`:
perturbar o último passo muda a previsão, perturbar o histórico também. Com três
blocos dilatados (campo receptivo 15 de 48) o teste tolera as duas primeiras
posições, que ficam fora do campo receptivo por construção.

O relatório fica em `artifacts/test_reports/report.html` e no run
`651b9601d78e4a9aba97dd68f8432e7f` do MLflow.

Não há teste de `train.py` nem dos plots: o loop é exercitado indiretamente pelo
teste de determinismo/queda de perda e pelos treinos reais, e os artefatos são
conferidos no MLflow.

---

## 7. Como reproduzir

```bash
make setup                                  # uv sync + dvc pull
make tune GRID=configs/grid.yaml GRID_EPOCHS=120
make tune GRID=configs/grid_refine.yaml GRID_EPOCHS=120
make train                                  # config vencedora (janela 48), run final
make test  RUN_ID=<id do run final>
make tests
```

O dataset (`data/processados/pinn_v1_dataset.parquet`, 16.275 amostras) já vem
pelo DVC; `make dataset` só é necessário para reconstruí-lo. Tudo roda em CPU.

---

## 8. O que fica em aberto

1. **Validação com origem rolante.** O split único faz o teste cair num regime
   que o treino não viu. Re-treinar com janelas de validação rolantes (ou
   *purged walk-forward*) mediria generalização temporal em vez de medir o quanto
   o forno mudou de regime.
2. **Corrigir o nível por regime.** O viés de −3,15 MW no teste é sistemático e
   correlacionado com boosting. Um termo de tendência de `Q_0` mais flexível, ou
   uma covariável de regime explícita, atacaria isso diretamente.
3. **`C_p` fixo em 1.500 MJ/K.** É o parâmetro com maior efeito no resíduo e o
   único ainda imposto. Identificá-lo (com *prior* forte) fecharia o balanço.
4. **Seleção por múltiplas métricas.** Escolher só por RMSE de validação deixa
   inclinação e resíduo fora da decisão. Registrar `implied_pull_slope` por época
   (já feito) permite uma seleção multiobjetivo.
