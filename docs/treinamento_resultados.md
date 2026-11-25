# Treinamento e resultados — v0.6.0

Este documento cobre a versão **0.6.0** da PINN gray-box: o que mudou em relação
às versões 0.1.0 e 0.5.0, como o treino está configurado, as três rodadas de busca
de hiperparâmetros, os números do run final, o diagnóstico do viés de regime, a
suíte de testes e o que ficou em aberto.

Para a visão completa (contexto industrial, formulação, MLOps, limitações e
revisão de citações), ver [`relatorio_tecnico.md`](relatorio_tecnico.md). Para a
montagem do modelo, [`arquitetura.md`](arquitetura.md).

Runs no experimento `pinn_gray_box` (MLflow em `http://127.0.0.1:5000`):

| Run | Papel | Tags |
|---|---|---|
| `4825b8346d3d458c87e7336ab820124e` | tuning v0.5, 1ª rodada (7 trials) | `stage=tuning` |
| `d427526147084a088c7868a1d1a85756` | tuning v0.5, 2ª rodada (5 trials) | `stage=tuning` |
| `69a712be700642259ecfa84fc54394ef` | run final v0.5.0 | `stage=final`, `version=v0.5.0` |
| `d1541370bacb429d9e573a409c710749` | recarga do run v0.5.0 | `stage=test` |
| `651b9601d78e4a9aba97dd68f8432e7f` | suíte na v0.5.0 | `stage=tests` |
| `c24e3b1af0cc483fb12df1da8a781695` | primeiro treino com `η_el` livre | `stage=train` |
| `72e981d6237e43de87d7e50c200b5d6e` | trial `etal_l1` (λ=1) | `version=v0.5.0` |
| `57a841912d2b40a499a9fbf79bcb35ec` | trial `etal_l2` (λ=2) | `version=v0.5.0` |
| `f0df7613b7fa478b8652327a66e4f02d` | trial `etal_l4` (λ=4) | `version=v0.5.0` |
| **`c1067fcb3e97455688b88a579a1faae2`** | **run final v0.6.0** | `stage=train`, `version=v0.6.0` |
| `d7f600f9aae44ea49c789073143cda1e` | recarga do run v0.6.0 | `stage=test`, `version=v0.6.0` |
| `6715c356ffe84de0be13ca64a827b65c` | suíte na v0.6.0 | `stage=tests` |

---

## 1. O que mudou em relação à 0.1.0

| Aspecto | v0.1.0 | v0.5.0 / v0.6.0 |
|---|---|---|
| Entrada | um ponto: `[t, ṁ, P_B, T_crown, T_bath]` | janela causal `[N, 48, 5]` (24 h a cada 30 min) |
| Backbone | MLP 32-32 ponto a ponto | TCN causal (3 blocos dilatados 1-2-4, 32 canais, kernel 3) |
| Saída | `Q̂_NG` **e** `T̂_bath` | só `Q̂_NG` (alvo = último passo da janela) |
| `dT/dt` no balanço | autograd sobre `T̂` reconstruída | diferenças finitas (`np.gradient`) sobre o `T_bath` **medido**, em K/h |
| Perda | `L_data + λ_phys·L_phys + λ_bounds·L_bounds + λ_temp·L_temp` | idem, **sem** `λ_temp` |
| `η_el` | fixo 1,0 | fixo 1,0 na v0.5.0, **identificado** na v0.6.0 |
| Parâmetros | 8.839 | 9.062 (v0.5.0) / 9.063 (v0.6.0) |
| Split | cronológico 70/15/15 + embargo de 3 h | idem, agora **janelas construídas dentro de cada split** |

Duas motivações guiaram a mudança estrutural:

1. **A temperatura não deveria ser prevista.** O `T̂` da v0.1 existia apenas para
   que o autograd fornecesse `dT/dt`. Isso deixava a derivada "livre": a rede
   podia deformar `T̂` — e com ela o resíduo — em vez de aprender o balanço.
   Usando o termopar medido, o resíduo passa a medir o fechamento real de energia.
2. **O forno tem histerese.** A potência de gás responde ao histórico térmico
   (inércia do banho, liga/desliga do boosting), que um MLP ponto a ponto não
   consegue ver. A janela deslizante dá esse contexto sem recorrer a *features*
   manuais defasadas.

Como consequência, o RMSE físico do teste **não é comparável** entre as versões:
o da v0.1 era parcialmente autoinduzido pela rede, o da v0.5/v0.6 é o erro de
fechamento com derivada medida e `C_p` fixo.

A v0.6.0 muda **uma única coisa** em relação à v0.5.0: `η_el` deixa de ser
constante e passa a ser parâmetro identificado com limites [0, 1]. A motivação
está na §6 (diagnóstico do viés). Junto veio uma correção de reprodutibilidade:
`cfg.train.seed` agora é aplicado antes de `build_model`, então dois treinos com
a mesma config partem dos mesmos pesos.

---

## 2. Configuração final (run `c1067fcb`)

```yaml
data:   window_length 48 (stride 1)   # 24 h de contexto
model:  backbone tcn, canais [32,32,32], kernel 3, C_p 1500 MJ/K, η_el init 1.0
loss:   λ_physics 2.0, λ_bounds 1.0,
        η_c ∈ [0,30; 0,60], h_u ∈ [1500; 3000] MJ/t, η_el ∈ [0; 1]
train:  150 épocas, AdamW lr 1e-3 (cosine até 2%), weight_decay 1e-5,
        grad_clip 5, batch 512, physics_lr_multiplier 50, seed 42
```

O fator `physics_lr_multiplier = 50` existe porque `η_c`, `Q_0`, `h_u` e `η_el`
recebem gradiente de um único resíduo escalar, enquanto a rede recebe gradiente
de milhares de janelas; sem o multiplicador os parâmetros físicos praticamente
não saem da inicialização dentro de 150 épocas.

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

### Regime por split

| Covariável | Treino | Validação | Teste |
|---|---|---|---|
| boosting ligado | 24,9 % | 98,8 % | 94,5 % |
| `P_B` mediano (MW) | 0,00 | 2,98 | 1,80 |
| pull médio (t/h) | 27,0 | 34,0 | 34,2 |
| `T_bath` médio (°C) | 1.145,2 | 1.110,9 | 1.128,4 |
| `Q_NG` médio (MW) | 47,5 | 49,4 | 53,9 |
| inclinação OLS `Q_NG ~ P_B` | −1,64 MW/MW | −3,28 MW/MW | **+0,96 MW/MW** |

É esse desalinhamento que explica os resultados da §5 e da §6.

---

## 3. Busca de hiperparâmetros

Três rodadas, todas de 120 épocas, seleção sempre por validação.

**1ª rodada — `configs/grid.yaml`** (vencedor: `tcn_w48_phys2`)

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

**3ª rodada — `configs/grid_bias.yaml`** (`η_el` identificado, motivada pela §6)

| Trial | λ | Val RMSE | Test RMSE | Viés teste | `η_el` | Inclinação | No envelope? |
|---|---|---|---|---|---|---|---|
| `etal_l2` | 2 | **2,309 MW** | 3,447 MW | −2,92 MW | 0,956 | 4,036 GJ/t | **sim** |
| `etal_l4` | 4 | 2,638 MW | 2,974 MW | −2,13 MW | 0,932 | 3,521 GJ/t | **não** |
| `etal_l1` | 1 | 2,589 MW | 4,433 MW | −4,02 MW | 0,808 | 3,795 GJ/t | sim |

Leituras:

- **Janela maior vale mais que capacidade.** Dobrar a janela de 24 para 48
  amostras (12 h → 24 h de contexto) foi o único ajuste que melhorou validação e
  teste ao mesmo tempo na 1ª rodada; dobrar canais ou adicionar dropout não
  repetiu o ganho.
- **A física ajuda no nível, atrapalha na inclinação.** `data_only` tem o pior
  teste e a pior inclinação implícita (4,44 GJ/t, fora do envelope); λ=2 é o
  ponto onde validação e inclinação ficam boas juntas. λ=8 tem o melhor teste —
  mas às custas da validação (2,90 MW), então não foi escolhido.
- **TCN ≈ GRU.** Com 9 mil parâmetros, o GRU fica a 0,13 MW do TCN na validação.
  Não há sinal, neste tamanho de dados, para preferir recorrência.
- **O ranking por validação não transporta para o teste.** O melhor teste entre
  os 12 primeiros trials é `w48_phys8` (2,553 MW) com validação 2,897 — se a
  escolha fosse por teste, seria outro modelo. Isso é um limite do split único,
  não do tuning.
- **`η_el` livre não abre um novo patamar.** A melhor combinação
  (`etal_l2`) melhora validação e viés e mantém o envelope, mas os ganhos são da
  ordem do desvio entre sementes (§6.2). `etal_l4` mostra o trade-off: menos viés,
  inclinação fora do envelope.

---

## 4. Run final

Run `c1067fcb3e97455688b88a579a1faae2`, config em
`artifacts/runs/tuning/best_config.yaml`, artefatos em `evaluation/` do run.

| Split | PINN RMSE | MAE | Viés | MAPE | R² | Baseline OLS RMSE | Resíduo físico |
|---|---|---|---|---|---|---|---|
| treino | 1,959 MW | 1,321 MW | −0,092 MW | 2,85 % | 0,741 | 2,603 MW | 1,721 MW |
| validação | 2,309 MW | 1,694 MW | −0,216 MW | 3,49 % | 0,364 | 3,626 MW | 1,720 MW |
| teste | 3,447 MW | 3,063 MW | −2,918 MW | 5,62 % | −1,884 | 6,006 MW | 1,905 MW |

No teste, a PINN reduz o RMSE em **42,6 %** frente ao baseline OLS, mas o R²
negativo (−1,88) mostra que ela ainda é pior que prever a média do próprio teste
— o mesmo fenômeno da v0.1, atenuado em relação à v0.5.

**Parâmetros identificados**

| Parâmetro | Valor |
|---|---|
| `η_c` na temperatura mediana do banho | 0,495 |
| `dη_c/dT` | −0,100 por 100 K |
| `h_u` | 1.997 MJ/t |
| `Q_0` (início da série) | 8,71 MW |
| Deriva de `Q_0` | +1,42 MW/ano |
| `η_el` | **0,956** |
| Inclinação implícita de pull (`h_u/η_c`) | **4,036 GJ/t** |
| Dentro do envelope 3,6–6,6 GJ/t? | **sim** (`implied_slope_in_envelope = 1`) |
| Baseline OLS | 1,423 GJ/t (fora) |

Esse continua sendo o resultado mais importante: a v0.1 entregava 3,413 GJ/t, 0,19
abaixo do piso do envelope; a v0.6 entrega 4,036 GJ/t, dentro da faixa, sem
nenhum ajuste manual — o valor surge do balanço com derivada medida.

Os parâmetros estruturais (`η_c`, `h_u`, `Q_0`) praticamente não se moveram em
relação à v0.5.0, o que indica que a identificação de `η_el` não perturbou o
resto do modelo.

### Recarga do run

`make test RUN_ID=c1067fcb3e97455688b88a579a1faae2` recarrega o pickle do MLflow,
remonta as janelas e reavalia o teste: **3,436 MW** contra 3,447 MW do treino
(0,3 % de diferença, ruído de ponto flutuante/ordem de redução). O run de teste
é `d7f600f9aae44ea49c789073143cda1e`.

---

## 5. v0.1.0 vs v0.5.0 vs v0.6.0

| Métrica (teste) | v0.1.0 | v0.5.0 | v0.6.0 |
|---|---|---|---|
| RMSE | 3,403 MW | 3,662 MW | 3,447 MW |
| MAE | — | 3,285 MW | 3,063 MW |
| Viés | −2,833 MW | −3,153 MW | −2,918 MW |
| R² | −1,82 | −2,26 | −1,88 |
| RMSE do resíduo físico | 1,299 MW¹ | 1,984 MW | 1,905 MW |
| Inclinação implícita | 3,413 GJ/t (fora) | 4,034 GJ/t (dentro) | **4,036 GJ/t (dentro)** |
| Val RMSE | 2,528 MW | 2,315 MW | **2,309 MW** |
| Redução de RMSE vs. OLS | 43,1 % | 39,0 % | 42,6 % |

¹ não comparável: derivada por autograd sobre temperatura prevista.

A v0.6.0 recupera quase todo o terreno perdido pela v0.5.0 no teste, mantendo o
ganho estrutural (derivada medida, inclinação no envelope) e melhorando validação,
viés, R² e resíduo físico. A v0.1 ainda tem RMSE de teste 0,04 MW menor — mas com
inclinação 0,19 GJ/t abaixo do piso do envelope e resíduo físico não comparável;
não é uma vitória, é menor restrição física.

---

## 6. O viés de regime

### 6.1 Anatomia

Resíduo no teste (`medido − previsto`, positivo = subestimação), 2.389 janelas:

| Recorte | Resíduo médio | n |
|---|---|---|
| boosting **ligado** | **+3,08 MW** | 2.232 |
| boosting desligado | +0,56 MW | 157 |
| `P_B` = 0 | +0,74 MW | 133 |
| 0 < `P_B` ≤ 1 MW | −0,13 MW | 50 |
| 1 < `P_B` ≤ 3 MW | +3,10 MW | 2.200 |
| `P_B` > 3 MW | +10,53 MW | 6 |

Por mês: dez/2023 **+1,95**, jan/2024 **+2,28**, fev/2024 **+3,97 MW** — o viés
cresce ao longo do teste. O baseline OLS erra na mesma direção e com o dobro da
magnitude: +5,57 MW, crescendo de +4,20 para +6,87 MW no mesmo período.

A causa é a mudança de sinal da relação `Q_NG ~ P_B` entre validação (−3,28) e
teste (+0,96), combinada com `P_B` quase constante no teste (p50 1,80, p90 1,81)
contra a distribuição bimodal do treino (0 ou ~3). O modelo aprende "boosting
ligado ⇒ menos gás" e extrapola para um regime em que o forno, com mais pull e
banho mais frio, queima **mais**.

### 6.2 O que a identificação de `η_el` mudou — e o que não mudou

`η_el` identificado ficou em **0,956**, perto do 1,0 original. O efeito medido:

| | v0.5.0 (`η_el` = 1) | v0.6.0 (`η_el` livre) |
|---|---|---|
| Val RMSE | 2,315 MW | 2,309 MW |
| Test RMSE | 3,662 MW | 3,447 MW |
| Viés teste | −3,153 MW | −2,918 MW |
| Resíduo físico | 1,984 MW | 1,905 MW |
| Inclinação | 4,034 | 4,036 |

Como o mínimo de validação ocorre na época ~5, a seleção de checkpoint é instável
e um par de runs não é evidência suficiente. Foi feito um estudo de 3 sementes
(42, 43, 44), 150 épocas, mesma config:

| Variante | Val RMSE média ± desvio | Test RMSE média ± desvio |
|---|---|---|
| `η_el` fixo em 1,0 | 2,399 ± 0,062 MW | 3,850 ± 0,306 MW |
| `η_el` identificado | **2,371 ± 0,054 MW** | **3,718 ± 0,300 MW** |

A melhora é consistente em sinal, mas **menor que o desvio entre sementes**.
Conclusão: `η_el` identificado é uma melhora pequena e fisicamente mais honesta,
não a solução do viés. O viés residual de −2,9 MW **permanece** e não é corrigível
por parâmetro: exigiria `η_el < 0`, e o treino/validação (onde o sinal é negativo)
não sustenta isso. Corrigi-lo com informação do teste seria vazamento.

O tratamento correto é de protocolo — validação com origem rolante, para que o
regime de boosting entre no treino — e está na lista de próximos passos (§8).

---

## 7. Testes

```bash
make tests     # 45 casos, ~2 s
```

| Arquivo | Casos | Cobre |
|---|---|---|
| `test_data.py` | 11 | diferenças finitas (rampa exata, unidades K/h, **convergência quadrática** em senoide, cadência irregular, série curta), janelas (`count/shape`, stride, conteúdo escalado, alvo no último passo, **nunca cruzam split**) e embargo do split temporal |
| `test_model.py` | 14 | entrada `[N,W,5]`, forward finito, resíduo usa a derivada **medida** (sem autograd), não existe mais saída de temperatura, a previsão **usa o histórico** da janela, TCN e GRU disponíveis, backbone inválido rejeitado, `η_c` linear, `Q_0` com deriva, `η_el` aprendível e limitado, determinismo e queda da perda |
| `test_physics.py` | 10 | sinal/unidades do resíduo, termo de acumulação K/h→MW, `P_B` e `ṁ` no lugar certo, diferenciabilidade em `Q_NG`, penalidade de bounds (η_c, h_u **e η_el**: dentro, acima, abaixo, gradiente) |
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
`6715c356ffe84de0be13ca64a827b65c` do MLflow.

Não há teste de `train.py` nem dos plots: o loop é exercitado indiretamente pelo
teste de determinismo/queda de perda e pelos treinos reais, e os artefatos são
conferidos no MLflow.

---

## 8. Como reproduzir

```bash
make setup                                  # uv sync + dvc pull
make tune GRID=configs/grid.yaml GRID_EPOCHS=120
make tune GRID=configs/grid_refine.yaml GRID_EPOCHS=120
make tune GRID=configs/grid_bias.yaml GRID_EPOCHS=120   # η_el identificado
make train                                  # config vencedora (janela 48), run final
make test  RUN_ID=c1067fcb3e97455688b88a579a1faae2
make tests
```

O dataset (`data/processados/pinn_v1_dataset.parquet`, 16.275 amostras) já vem
pelo DVC; `make dataset` só é necessário para reconstruí-lo. Tudo roda em CPU
(~1 min para 150 épocas).

A partir da v0.6.0 o seed controla também a inicialização dos pesos, então
`make train EPOCHS=150` reproduz o run final bit a bit (a menos de *nondeterminism*
de convolução).

---

## 9. O que fica em aberto

1. **Validação com origem rolante.** O split único faz o teste cair num regime
   que o treino não viu, e a validação é um regime ainda mais atípico (boosting a
   3 MW em 98,8 % do tempo). É a causa raiz do viés de −2,9 MW e da escolha de
   checkpoint na época 5. Re-treinar com janelas *walk-forward* purgadas mediria
   generalização temporal de verdade.
2. **Covariável de regime explícita.** Um indicador lento (pull médio de 24 h,
   fração de boosting na janela, `T_bath` relativo à média móvel) pode tornar o
   nível identificável sem vazamento.
3. **`C_p` fixo em 1.500 MJ/K.** É o parâmetro com maior efeito no resíduo e o
   único ainda imposto. Identificá-lo (com *prior* forte) fecharia o balanço.
4. **Seleção por múltiplas métricas.** Escolher só por RMSE de validação deixa
   inclinação e resíduo fora da decisão — e o ranking por validação não
   transportou para o teste (`w48_phys8` é o melhor teste entre os trials).
   Registrar `implied_pull_slope` por época (já feito) permite seleção
   multiobjetivo.
5. **Incerteza.** *Ensemble* de sementes ou *last-layer Laplace* daria intervalos
   de predição baratos no tamanho atual do modelo.
