# Treinamento e resultados — v0.7.0

Este documento cobre as versões **0.6.0 e 0.7.0** da PINN gray-box: o que mudou
em relação a 0.1.0/0.5.0, como o treino está configurado, as rodadas de busca de
hiperparâmetros, os números do run final, o diagnóstico do viés de regime, o
protocolo walk-forward e o ensemble de sementes introduzidos na v0.7.0, a suíte
de testes e o que ficou em aberto.

A v0.7.0 é um marco de **protocolo**, não de arquitetura: as três mudanças de
modelo testadas (covariável de regime, `C_p` identificado, seleção multiobjetivo)
foram medidas e **não** melhoraram o resultado, e por isso ficaram desligadas na
configuração final. O que ficou foi a validação walk-forward, o ensemble e o
diagnóstico — ver §9.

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
| **`c1067fcb3e97455688b88a579a1faae2`** | run final v0.6.0 (histórico) | `stage=train`, `version=v0.6.0` |
| `d7f600f9aae44ea49c789073143cda1e` | recarga do run v0.6.0 | `stage=test`, `version=v0.6.0` |
| `6715c356ffe84de0be13ca64a827b65c` | suíte na v0.6.0 | `stage=tests` |
| `12e15b3972684258b3a1e7171da6f822` | ablação v0.7 (pai, 5 trials) | `stage=tuning` |
| `f1f4eb8ab136405795b6003eb901af62` | ablação `v06_equiv` (controle) | `trial=v06_equiv` |
| `21a0cce1f6f648d3bfa81116c79a51c5` | ablação `regime` | `trial=regime` |
| `15f1475e4ac24a2e826cf14dd510fa82` | ablação `regime_cp` | `trial=regime_cp` |
| `f7f5048adb9a43a49babd602dc8c5e6d` | ablação `multiobjective` | `trial=multiobjective` |
| `fa974a92522e47178f2681b8b0268e55` | ablação `full` | `trial=full` |
| `0016521a5de0449ea0c50bde8004606e` | walk-forward v0.7 (4 folds) | `stage=walkforward` |
| `6694bebabfb347fa8c9e45d60a00c8c1` | walk-forward da receita v0.6 (controle) | `stage=walkforward` |
| **`84d25957090e47aea8dda559f69b90e2`** | **run final v0.7.0** | `stage=train`, `version=v0.7.0` |
| `9855337210f74f5f8a95357f922c5d49` | ensemble de 5 sementes | `stage=ensemble`, `version=v0.7.0` |
| `faf75f02767f45418caed1dbecf9d308` | suíte na v0.7.0 (73 testes) | `stage=tests` |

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

## 2. Configuração final (run `84d25957`)

```yaml
data:   window_length 48 (stride 1)   # 24 h de contexto
        regime_features false      # testado e rejeitado na v0.7 (§9.3)
model:  backbone tcn, canais [32,32,32], kernel 3, C_p 1500 MJ/K (fixo)
        identify_cp false           # testado e rejeitado na v0.7 (§9.3)
        η_el init 1.0 (identificado)
loss:   λ_physics 2.0, λ_bounds 1.0,
        η_c ∈ [0,30; 0,60], h_u ∈ [1500; 3000] MJ/t, η_el ∈ [0; 1],
        C_p ∈ [1200; 1800] (só usado se identify_cp)
train:  150 épocas, AdamW lr 1e-3 (cosine até 2%), weight_decay 1e-5,
        grad_clip 5, batch 512, physics_lr_multiplier 50, seed 42
        selection val_loss          # multiobjective disponível (§9.3)
```

O fator `physics_lr_multiplier = 50` existe porque `η_c`, `Q_0`, `h_u` e `η_el`
recebem gradiente de um único resíduo escalar, enquanto a rede recebe gradiente
de milhares de janelas; sem o multiplicador os parâmetros físicos praticamente
não saem da inicialização dentro de 150 épocas.

O checkpoint é escolhido por `loss_total` de **validação** (modo `val_loss`); a
v0.7.0 oferece também `selection: multiobjective`, que soma 0,5 MW de penalidade a
checkpoints com inclinação fora do envelope — desligado na config final porque é
inerte nesta série (§9.3). O teste é avaliado uma única vez, no fim, e nunca
participa da seleção.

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

Três rodadas, todas de 120 épocas, seleção sempre por validação. A ablação da
v0.7.0 (5 trials) não é busca de hiperparâmetro: ela isola o efeito de cada
mudança de modelo e está em §9.3.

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

Run `c1067fcb3e97455688b88a579a1faae2` (v0.6.0), **reproduzido na v0.7.0** como
`84d25957090e47aea8dda559f69b90e2` com a mesma config e o mesmo seed: os números
abaixo são idênticos até a terceira casa, o que confirma que as mudanças de
código da v0.7.0 não alteraram a receita validada. Artefatos em `evaluation/` do
run.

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

A recarga do checkpoint final (`84d25957…`) foi feita pelo `model.pt` local:
carregar `state_dict` + config + scaler e reavaliar as mesmas janelas dá
**3,436 MW** contra 3,447 MW do treino (0,3 % — ordem de redução/ponto flutuante;
mesmo valor da recarga da v0.6.0). O caminho `make test RUN_ID=...` (download do
artefato via MLflow) **travou** neste ambiente ao baixar o pickle do modelo, o
mesmo problema já registrado na v0.6.0; a consistência do checkpoint foi validada
pelo arquivo local, que é o que o `cmd_test` acabaria usando depois do download.

---

## 5. v0.1.0 vs v0.5.0 vs v0.6.0 (e v0.7.0)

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

O tratamento correto é de protocolo — validação com origem rolante — e foi
implementado na v0.7.0; os resultados estão em §9.

---

## 7. Testes

```bash
make tests     # 73 casos, ~2 s
```

| Arquivo | Casos | Cobre |
|---|---|---|
| `test_data.py` | 16 | diferenças finitas (rampa exata, unidades K/h, **convergência quadrática** em senoide, cadência irregular, série curta), janelas (forma, stride, conteúdo escalado, alvo no último passo, **nunca cruzam split**), embargo e os **descritores de regime** (causalidade, neutralidade, limites, canais extras) |
| `test_model.py` | 19 | entrada `[N,W,5|8]`, forward finito, resíduo usa a derivada **medida** (sem autograd), não existe saída de temperatura, a previsão **usa o histórico**, TCN/GRU, backbone inválido, `η_c` linear, `Q_0` com deriva, `η_el` aprendível e limitado, `C_p` identificado só quando habilitado e limitado, **seleção multiobjetivo**, determinismo e queda de perda |
| `test_physics.py` | 11 | sinal/unidades do resíduo, termo de acumulação K/h→MW, `P_B` e `ṁ` no lugar certo, diferenciabilidade em `Q_NG`, penalidades de bounds (η_c, h_u, **η_el**, **C_p**) |
| `test_envelope.py` | 7 | envelope 3,6–6,6 GJ/t, `h_u/η_c`, parâmetros de literatura dentro, v0.1 sinalizado fora, bordas inclusivas, `η_c(T)` e `Q_0` |
| `test_walkforward.py` | 8 | folds cronológicos e disjuntos, purga entre blocos, treino expansivo, cobertura da cauda da série, fatiamento dos frames, perfil de regime, média/desvio do resumo, validações de entrada |
| `test_uncertainty.py` | 9 | média/desvio/quantis do ensemble, cobertura, largura de intervalo, CRPS (ensaio perfeito, viés, escala), relatório e resumo de parâmetros |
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
`faf75f02767f45418caed1dbecf9d308` do MLflow.

Não há teste de `train.py` nem dos plots: o loop é exercitado indiretamente pelo
teste de determinismo/queda de perda e pelos treinos reais, e os artefatos são
conferidos no MLflow. O módulo de walk-forward é testado só na aritmética de
folds (o treino por fold é o mesmo `train()`, já coberto).

---

## 8. Como reproduzir

```bash
make setup                                  # uv sync + dvc pull
make tune GRID=configs/grid.yaml GRID_EPOCHS=120
make tune GRID=configs/grid_refine.yaml GRID_EPOCHS=120
make tune GRID=configs/grid_bias.yaml GRID_EPOCHS=120   # η_el identificado
make tune GRID=configs/grid_v07.yaml GRID_EPOCHS=120    # ablação da v0.7
make train                                  # config final, run final
make walkforward                            # 4 folds purgados, 150 épocas
make ensemble                               # 5 sementes, 150 épocas
make test  RUN_ID=84d25957090e47aea8dda559f69b90e2
make tests
```

O dataset (`data/processados/pinn_v1_dataset.parquet`, 16.275 amostras) já vem
pelo DVC; `make dataset` só é necessário para reconstruí-lo. Tudo roda em CPU:
150 épocas levam ~1 min, o walk-forward ~3,5 min e o ensemble de 5 sementes ~4 min.

A partir da v0.6.0 o seed controla também a inicialização dos pesos, então
`make train EPOCHS=150` reproduz o run final bit a bit (a menos de *nondeterminism*
de convolução).

---

## 9. v0.7.0 — protocolo antes de parâmetro

A v0.7.0 executou os cinco itens de próximo passo do relatório anterior. O
resultado geral é assimétrico: o item de **protocolo** (walk-forward) mudou a
leitura dos resultados; os itens de **modelo** não se pagaram. Todos foram
medidos, e é isso que esta seção registra.

### 9.1 Protocolo walk-forward

`src/pinn_gray_box/walkforward.py` constrói folds de **origem expansiva**: os
primeiros 50 % da série são o treino mínimo; os 50 % restantes são cortados em 4
blocos de teste iguais, cada um precedido por um bloco de validação do mesmo
tamanho. Em cada fold:

- treino = tudo antes do bloco de validação do fold (cresce de 8.131 para 14.233
  amostras);
- validação = bloco imediatamente anterior ao teste (1.011 amostras);
- teste = bloco seguinte (1.017 amostras);
- **purga de 6 amostras (3 h)** entre treino→validação e validação→teste, para
  que a autocorrelação de 30 min não atravesse a fronteira;
- scaler e janelas são refeitos **por fold**, sempre com o scaler ajustado
  apenas no treino daquele fold.

As janelas de cada bloco têm 48 amostras e as 47 primeiras linhas de cada bloco
são aquecimento, como no split fixo.

O que o protocolo **não** resolve: o mix de regime. Mesmo no fold 0, o treino tem
10,3 % de tempo em boosting e o teste 95,5 % — a série inteira é assimétrica. O
walk-forward dá uma distribuição de desempenho, não um treino representativo.

### 9.2 Resultados walk-forward

Mesma receita, dois modelos: a receita da v0.6.0 (controle) e a receita candidata
da v0.7.0 (regime + `C_p` + seleção multiobjetivo). 4 folds × 150 épocas, seed do
fold = 42 + índice.

**Controle (receita v0.6.0)**

| Fold | Treino (amostras) | boosting treino/teste | Val RMSE | Test RMSE | Viés teste | Baseline | Ganho | Inclinação | `η_el` |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 8.131 | 10,3 % / 95,5 % | 3,573 | 3,582 | +2,563 | 4,490 | +20,2 % | 4,147 | 0,628 |
| 1 | 10.165 | 23,5 % / 83,5 % | 3,143 | 4,890 | −3,975 | 3,567 | −37,1 % | 3,684 | 0,851 |
| 2 | 12.199 | 29,0 % / 96,3 % | 3,375 | 1,639 | +0,487 | 3,725 | +56,0 % | 3,874 | 0,945 |
| 3 | 14.233 | 38,9 % / 100 % | 2,275 | 2,487 | −2,235 | 5,914 | +57,9 % | 3,949 | 0,947 |
| **média** | — | — | **3,091 ± 0,572** | **3,150 ± 1,407** | **−0,790 ± 2,893** | 4,424 | **+24,3 %** | **3,914 ± 0,191** | **0,843 ± 0,150** |

**Candidata (receita v0.7.0: regime + `C_p` + multiobjetivo)**

| Fold | Val RMSE | Test RMSE | Viés teste | Ganho | Inclinação | `η_el` | `C_p` |
|---|---|---|---|---|---|---|---|
| 0 | 3,433 | 3,455 | +2,839 | +23,1 % | 4,444 | 1,000 | 1500,0 |
| 1 | 2,518 | 3,612 | −2,614 | −1,3 % | 3,882 | 0,992 | 1486,6 |
| 2 | 1,841 | 4,997 | −4,324 | −34,1 % | 4,444 | 1,000 | 1500,0 |
| 3 | 2,380 | 2,707 | −2,443 | +54,2 % | 3,987 | 0,895 | 1496,7 |
| **média** | **2,543 ± 0,662** | **3,693 ± 0,955** | **−1,636 ± 3,101** | **+10,5 %** | **4,189 ± 0,298** | **0,972 ± 0,052** | 1495,8 |

Leituras:

- **O viés de −2,9 MW do split fixo não é uma propriedade do modelo, é uma
draw.** No walk-forward da mesma receita o viés médio é −0,79 MW, com desvio de
  2,9 MW e sinal trocado em dois dos quatro folds. O split fixo caiu justamente
  num bloco de viés negativo forte.
- **O RMSE walk-forward é pior que o do split fixo** (3,15 ± 1,41 contra 3,45
  pontual), como esperado: o modelo é sempre avaliado no futuro sem reaproveitar
  o período de teste, e os blocos iniciais têm treino pequeno.
- **A inclinação fica no envelope em todos os folds** (3,68–4,15 GJ/t), assim
  como no split fixo (4,04) — a propriedade física é a mais estável do trabalho.
- **O controle é melhor que a candidata** em todas as métricas agregadas: −15 %
  de RMSE, viés 2× menor, ganho sobre o baseline 2,3× maior. É por isso que a
  configuração final da v0.7.0 é a receita da v0.6.0.
- **O ganho sobre o baseline é instável** (−37 % a +58 %), o que é a mensagem
  central para quem for usar o modelo: em média a PINN ganha, mas há trimestres
  em que o OLS ganha. Um número único de "42,6 % de ganho" não se sustenta como
  expectativa.

### 9.3 Ablação das mudanças de modelo

5 trials, 120 épocas, seed 42, tudo o mais constante (`configs/grid_v07.yaml`):

| Trial | Regime | `C_p` id. | Seleção | Val RMSE | Test RMSE | Viés | Inclinação | `η_el` | `C_p` |
|---|---|---|---|---|---|---|---|---|---|
| `v06_equiv` | não | não | val_loss | **2,309** | **3,447** | **−2,918** | 4,036 | 0,952 | 1500,0 |
| `regime` | sim | não | val_loss | 2,502 | 3,672 | −3,177 | 4,064 | 0,952 | 1500,0 |
| `regime_cp` | sim | sim | val_loss | 2,502 | 3,672 | −3,178 | 4,064 | 0,952 | 1497,0 |
| `multiobjective` | não | não | multiobjetivo | **2,309** | **3,447** | **−2,918** | 4,036 | 0,952 | 1500,0 |
| `full` | sim | sim | multiobjetivo | 2,502 | 3,672 | −3,178 | 4,063 | 0,952 | 1497,0 |

- **`v06_equiv` reproduz a v0.6.0 exatamente** (2,309 / 3,447 / −2,92), o que
  valida o controle: as mudanças de código não alteraram o comportamento quando
  as opções estão desligadas.
- **Covariável de regime piora**: +0,19 MW na validação e +0,23 MW no teste. Os
  três agregados (fração de boosting, pull relativo, `T_bath` relativo) são
  quase constantes dentro da janela de 24 h e, como canais constantes, o TCN
  praticamente não os usa; o que sobra é variância extra. No walk-forward a
  diferença é maior ainda (3,69 contra 3,15 MW).
- **`C_p` identificado é inerte**: moveu 3 MJ/K (0,2 % do prior) e não mudou
  nenhuma métrica. O termo de acumulação `C_p·dT/dt` é pequeno frente ao balanço
  para o ruído do termopar; o dado não tem informação para separar `C_p` de
  `Q_0`. O prior de 1.500 MJ/K fica.
- **Seleção multiobjetivo é um no-op aqui**: todos os checkpoints já estão dentro
  do envelope 3,6–6,6 GJ/t, então o score é igual ao RMSE. Fica implementada e
  testada, pronta para runs em que a plausibilidade esteja em jogo (foi o caso
  de `w48_phys8` no grid de 2023).

### 9.4 Ensemble de sementes e incerteza

5 sementes (42–46), 150 épocas, receita final (`make ensemble`):

| Métrica | Valor |
|---|---|
| RMSE do ensemble (média dos membros) | **3,315 MW** |
| RMSE médio dos membros | 3,350 ± 0,606 MW |
| Viés do ensemble | −2,739 MW |
| Desvio preditivo médio | 0,773 MW |
| Largura média do intervalo 90 % | 1,723 MW |
| **Cobertura do intervalo 90 %** | **7,4 %** |
| CRPS | 2,574 MW |
| Correlação \|erro\| × desvio | 0,39 |
| RMSE do baseline OLS | 6,006 MW |

Parâmetros entre sementes: `η_el` 0,939 ± 0,065; `η_c(1150 °C)` 0,532 ± 0,033;
`h_u` 1.987 ± 15 MJ/t; `Q_0` 10,4 ± 1,8 MW; inclinação 3,751 ± 0,251 GJ/t.

Leituras:

- **O ensemble melhora a predição pontual** (3,315 contra 3,350 do membro médio):
  a média cancela parte da variância de inicialização.
- **A cobertura é péssima: 7,4 % para um intervalo nominal de 90 %.** O desvio
  entre sementes (0,77 MW) é muito menor que o erro real (3,3 MW), porque o erro
  é de **regime**, não de inicialização. Um ensemble de sementes não é uma
  incerteza calibrada e não deve ser apresentado como intervalo de confiança.
- **Duas das cinco sementes caem fora do envelope** de inclinação (3,41 e 3,59
  GJ/t). O valor 4,036 do run final é uma draw favorável: a propriedade física é
  estável entre folds e entre arquiteturas, mas não entre sementes.
- **O espalhamento tem algum sinal**: correlação 0,39 entre \|erro\| e desvio
  preditivo. Serve para *priorizar* revisão humana, não para calibrar.

### 9.5 O que fica da v0.7.0

| Item do §11 anterior | Status | Resultado |
|---|---|---|
| Walk-forward purgado | **feito e adotado** | 3,150 ± 1,407 MW; viés −0,79 ± 2,89 MW; melhor que o split fixo como leitura de generalização |
| Covariável de regime | feito, **rejeitado** | piora validação, teste e walk-forward |
| Identificar `C_p` | feito, **rejeitado** | parámetro inerte (0,2 % de movimento); prior mantido |
| Seleção multiobjetivo | feito, **disponível** | no-op nesta série (todos os checkpoints no envelope), testado |
| Incerteza por ensemble | feito, **com ressalva** | melhora a predição pontual, mas cobertura 7 % — não é intervalo de confiança |

A decisão de manter a receita da v0.6.0 na `configs/base.yaml` é deliberada: as
opções novas continuam no schema (e no grid de ablação), mas o modelo publicado é
o que sobreviveu à comparação walk-forward.

---

## 10. O que fica em aberto

1. **Calibração da incerteza.** O ensemble de sementes não cobre o erro de
   regime. Conformal prediction sobre os resíduos walk-forward (ou um termo
   explícito de incerteza de regime) daria intervalos com cobertura honesta sem
   fingir que a inicialização é a única fonte de erro.
2. **Covariável de regime desenhada para o backbone.** Os três agregados
   falharam como canais constantes. Alternativas: concatenar o descritor só na
   cabeça (fora da convolução), usar um segundo encoder lento, ou condicionar
   `η_el` ao regime (`η_el = f(boost_fraction)`).
3. **`C_p` com mais informação.** Identificá-lo exige excitacão térmica
   (paradas, mudanças de pull) ou medição de massa/vazão; com o sinal atual ele
   é confundível com `Q_0`. Um experimento controlado de resfriamento aquecimento
   fecharia o balanço.
4. **Horizonte de previsão.** O modelo prevê o instante seguinte. Prever 1–8 h à
   frente (multi-step) é o uso operacional, e o walk-forward já dá o arcabouço de
   avaliação.
5. **Blocos walk-forward iniciais.** Os dois primeiros folds têm treino pequeno e
   puxam a média para cima. Uma variante com treino mínimo maior (60–70 %) ou
   *rolling* (janela fixa) mostraria se o ganho do fold 3 é o regime permanente.

