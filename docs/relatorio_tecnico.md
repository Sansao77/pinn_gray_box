# Relatório técnico — PINN gray-box para o forno de vidro float

**Versão do código:** `0.6.0`
**Período dos dados:** 2022-11 a 2024-02 (amostras de 30 min)
**Run final:** `c1067fcb3e97455688b88a579a1faae2` (MLflow, `stage=train`, `version=v0.6.0`)
**Documentos irmãos:** [`arquitetura.md`](arquitetura.md) (como o modelo é montado) e
[`treinamento_resultados.md`](treinamento_resultados.md) (histórico de tuning e resultados).

---

## 1. Resumo executivo

O objetivo do trabalho é responder a uma pergunta de engenharia: **um modelo
híbrido pequeno — rede neural com o balanço de energia do forno imposto como
restrição — prevê o consumo de gás natural melhor que o gray-box estacionário e
ainda entrega parâmetros físicos interpretáveis?**

A resposta é **sim, com ressalvas quantificadas**. Na versão 0.6.0:

| Indicador (split de teste, nunca usado em seleção) | Valor |
|---|---|
| RMSE da PINN | **3,447 MW** |
| RMSE do baseline gray-box OLS | 6,006 MW |
| Redução de RMSE vs. baseline | **42,6 %** |
| Viés (PINN − medido) | **−2,918 MW** |
| R² | −1,88 |
| RMSE do resíduo do balanço de energia | 1,905 MW |
| Inclinação implícita de pull (`h_u/η_c`) | **4,036 GJ/t** — dentro do envelope 3,6–6,6 GJ/t |
| Inclinação do baseline OLS | 1,423 GJ/t — fora do envelope |
| `η_el` (eficiência da energia de boosting) | **0,956** (identificado, não fixado) |

O resultado central não é o RMSE: é que a inclinação implícita de pull
(`h_u/η_c`) emerge **dentro do envelope da literatura** sem nenhum ajuste manual,
enquanto o baseline linear entrega 1,42 GJ/t — menos da metade do piso. A física
explícita está restringindo o espaço de hipóteses de forma útil.

O resultado negativo também é claro e está documentado na §7: **o viés de regime
do split de teste não foi fechado**. A PINN subestima o gás em ~2,9 MW no período
de teste, e a análise mostra que esse desvio não é um coeficiente físico mal
identificado — é uma mudança de regime que o treino e a validação não contêm. A
solução correta é de **protocolo de avaliação** (validação com origem rolante),
não de mais capacidade ou de mais um parâmetro ajustável.

---

## 2. Contexto industrial e formulação do problema

Um forno de vidro float consome gás natural principalmente para manter o banho de
estanho e a massa de vidro na faixa de 1.100–1.200 °C. A potência útil é gasta em
três lugares: aquecer a carga até a temperatura de trabalho, compensar perdas
estruturais (refratário, regeneradores, aberturas) e cobrir a energia elétrica
injetada pelo *boosting* — eletrodos que compensam a perda de calor na soleira.

O modelo gray-box do projeto escreve esse balanço em regime permanente e resolve
para a potência de gás:

```
Q_NG = [ Q_0 + h_u · ṁ − η_el · P_B ] / η_c                          (2)
```

com `ṁ` a produção (t/h), `P_B` a potência de boosting (MW), `Q_0` as perdas
estruturais (MW), `h_u` a entalpia útil por tonelada (MJ/t) e `η_c` a eficiência
de combustão. A PINN precisa da forma **transiente**, porque o banho acumula
energia e o dado é uma série de 30 min:

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ         (1)
```

Todos os termos em MW (`C_p·dT/dt` em MJ/K × K/h ÷ 3600). A equação (1) é a
perda física do treino; a rede só precisa acertar `Q_NG`, porque todo o resto é
medição ou parâmetro identificado.

### Por que não regressão pura

O baseline OLS da própria equação (2), ajustado no treino, tem RMSE de teste
**6,006 MW** e inclinação de pull **1,423 GJ/t** — quatro vezes abaixo do
envelope físico. O motivo é que `Q_0`, `η_c` e `h_u` são constantes globais: o
modelo não consegue absorver a variação operacional (pull, boosting, temperatura
de banho) sem inflar um dos coeficientes. A PINN mantém a estrutura física e
deixa a rede aprender o desvio *em torno* dela, com `λ_physics` controlando o
quanto esse desvio pode se afastar do balanço.

### Envelope de referência

O envelope de inclinação implícita de pull usado como teste de sanidade é
**3,6–6,6 GJ/t** (`PULL_SLOPE_ENVELOPE_GJ_PER_T` em `physics.py`), compatível com
o consumo específico típico de fornos float (5–7,25 GJ/t de energia total). É um
critério de plausibilidade, não um ajuste: nenhum parâmetro é calibrado para
cair dentro dele.

---

## 3. Dados

### 3.1 Da tag bruta ao dataset de modelagem

`data/brutos/dataset.csv` tem 121.435 linhas e 90 colunas de tags industriais. O
pipeline (`make dataset`, `src/pinn_gray_box/data.py`) aplica:

1. reamostragem em 30 min e interpolação com limite de 2 h;
2. descarte de linhas sem `extraction_ton` (cobertura ~30,6 % — é o que define `ṁ`);
3. filtros de plausibilidade: LHV ∈ [7000, 10500] kcal/Nm³, pull ∈ [200, 1500] t/d,
   temperaturas ∈ [200, 1750] °C, `Q_NG ≥ 5 MW`;
4. mediana móvel de 5 amostras nas temperaturas de termopar (reduz ruído da
   derivada);
5. deduplicação temporal.

Resultado: **16.275 amostras** (`data/processados/pinn_v1_dataset.parquet`,
versionado por DVC).

### 3.2 Pseudo-replicação: o cuidado que define o split

As tags são registradas a cada poucos segundos; reamostrar em 30 min produz
amostras **altamente autocorrelacionadas** — 48 amostras consecutivas descrevem
24 h do mesmo estado térmico. Tratar cada linha como observação independente
infla qualquer métrica. Duas medidas respondem a isso:

- **split cronológico** 70/15/15 com embargo de 6 amostras (3 h) nas fronteiras,
  nunca aleatório — um split aleatório vazaria estado térmico entre treino e
  teste;
- **janelas construídas dentro de cada split**, com as primeiras
  `window_length − 1` linhas servindo apenas de aquecimento. Nenhuma janela
  atravessa a fronteira treino→validação→teste (há teste dedicado para isso,
  `test_windows_never_cross_a_split_boundary`).

| Split | Amostras | Janelas avaliadas | Início | Fim |
|---|---|---|---|---|
| treino | 11.392 | 11.345 | 2022-11 | 2023-10 |
| validação | 2.435 | 2.388 | 2023-10 | 2023-12 |
| teste | 2.436 | 2.389 | 2023-12 | 2024-02 |

### 3.3 O que muda entre os splits (a origem do problema)

| Covariável | Treino | Validação | Teste |
|---|---|---|---|
| boosting ligado | **24,9 %** | 98,8 % | 94,5 % |
| `P_B` mediano (MW) | 0,00 | 2,98 | 1,80 |
| `P_B` p90 (MW) | 3,00 | 3,01 | 1,81 |
| pull médio (t/h) | 27,0 | 34,0 | 34,2 |
| `T_bath` médio (°C) | 1.145,2 | 1.110,9 | 1.128,4 |
| `T_crown` médio (°C) | 1.498 | 1.481 | 1.481 |
| `Q_NG` médio (MW) | 47,5 | 49,4 | 53,9 |
| inclinação OLS `Q_NG ~ P_B` | −1,64 MW/MW | −3,28 MW/MW | **+0,96 MW/MW** |

Três coisas saltam:

1. o treino é dominado por boosting **desligado**, com `P_B` bimodal (0 ou ~3 MW);
2. validação e teste têm boosting quase sempre ligado, mas em **níveis
   diferentes** (2,98 vs 1,80 MW);
3. a relação empírica entre `Q_NG` e `P_B` **muda de sinal** entre validação e
   teste (de −3,28 para +0,96 MW/MW).

O item 3 é decisivo: `η_el` só é identificável se essa relação for estável. Ela
não é. Voltaremos a isso na §7.

---

## 4. Evolução das versões

| Aspecto | v0.1.0 | v0.5.0 | v0.6.0 |
|---|---|---|---|
| Entrada | 1 ponto `[t, ṁ, P_B, T_crown, T_bath]` | janela `[48, 5]` | janela `[48, 5]` |
| Backbone | MLP 32-32 | TCN causal (d = 1,2,4; 32 canais) | TCN causal |
| Saída | `Q̂_NG` **e** `T̂_bath` | `Q̂_NG` | `Q̂_NG` |
| `dT/dt` no balanço | autograd sobre `T̂` | diferenças finitas no `T_bath` medido | idem |
| Perda | `L_data + λ_p·L_phys + λ_b·L_bounds + λ_temp·L_temp` | sem `λ_temp` | sem `λ_temp` |
| `η_el` | fixo 1,0 | fixo 1,0 | **identificado** ∈ [0,1] |
| Parâmetros totais | 8.839 | 9.062 | 9.063 |

### 4.1 v0.1.0 — prova de conceito

A primeira versão usava um MLP ponto a ponto e previa `T_bath` como segunda
saída, para obter `dT/dt` por autograd. Funcionou como prova de conceito (RMSE de
teste 43,1 % abaixo do baseline), mas tinha duas falhas estruturais: a rede podia
**deformar a temperatura** para satisfazer o balanço (o resíduo físico de 1,299 MW
era parcialmente autoinduzido), e um MLP sem memória não vê histerese térmica.

### 4.2 v0.5.0 — derivada medida e janela temporal

Mudanças: `T_bath` medido com `dT/dt` por `numpy.gradient` dentro de cada split
(K/h, erro O(dt²) verificado em teste), janela causal de 48 amostras (24 h) e
backbone TCN/GRU. Resultado: validação 2,315 MW (8,4 % melhor que a v0.1),
inclinação 4,034 GJ/t **dentro do envelope**, mas teste 3,662 MW (−0,26 MW vs.
v0.1) e viés de −3,153 MW.

### 4.3 v0.6.0 — `η_el` identificado

A única mudança de modelagem: `η_el` deixou de ser constante 1,0 e passou a ser
`nn.Parameter` com penalidade de limites em [0, 1], no mesmo grupo de learning
rate dos demais parâmetros físicos (×50). A motivação veio do diagnóstico da §7:
se o boosting fosse corretamente valorado, o termo `η_el·P_B` não poderia
extrapolar com o sinal errado.

Também foi corrigido um defeito de reprodutibilidade: `cfg.train.seed` não
controlava a inicialização dos pesos (o CLI semeava `0` antes de construir o
modelo), então dois treinos com a mesma config podiam divergir. Agora o seed é
aplicado imediatamente antes de `build_model`.

---

## 5. Treinamento e tuning

### 5.1 Configuração final

```yaml
data:   window_length 48, window_stride 1        # 24 h de contexto
model:  backbone tcn, canais [32,32,32], kernel 3, C_p 1500 MJ/K, η_el init 1.0
loss:   λ_physics 2.0, λ_bounds 1.0,
        η_c ∈ [0,30; 0,60], h_u ∈ [1500; 3000] MJ/t, η_el ∈ [0; 1]
train:  150 épocas, AdamW lr 1e-3 (cosine até 2 %), weight_decay 1e-5,
        grad_clip 5, batch 512, physics_lr_multiplier 50, seed 42
```

O checkpoint é escolhido por `loss_total` de **validação**; o teste é avaliado
uma única vez, no fim.

### 5.2 Busca de hiperparâmetros (v0.5.0)

Duas rodadas de 120 épocas, seleção por validação:

| Rodada | Trial | Val RMSE | Test RMSE |
|---|---|---|---|
| 1 (`grid.yaml`) | **`tcn_w48_phys2`** | **2,315** | 3,662 |
| 1 | `gru_w24_phys2` | 2,450 | 3,050 |
| 1 | `tcn_w24_phys2` | 2,486 | 3,398 |
| 1 | `tcn_w24_low_lr` | 2,498 | 4,175 |
| 1 | `tcn_w24_data_only` (λ=0) | 2,793 | 5,411 |
| 1 | `tcn_w24_phys_soft` (λ=0,5) | 2,823 | 5,486 |
| 1 | `tcn_w24_phys_strong` (λ=8) | 2,997 | 2,793 |
| 2 (`grid_refine.yaml`) | `w48_dropout` | 2,329 | 3,785 |
| 2 | `w48_wide` (64 canais) | 2,500 | 3,556 |
| 2 | `w48_lr5e4` | 2,552 | 4,076 |
| 2 | `w48_phys4` | 2,612 | 2,886 |
| 2 | `w48_phys8` | 2,897 | 2,553 |

Leituras que sobreviveram ao projeto:

- **janela maior vale mais que capacidade**: 24 h de contexto foi o único ajuste
  que melhorou validação e teste juntos; dobrar canais ou usar dropout não
  repetiu o ganho;
- **λ=2 é o ponto de equilíbrio**: λ=0 piora tudo, λ=8 tem o melhor teste da
  primeira rodada (2,793) mas custa validação (2,997) — e escolher por teste
  seria vazamento;
- **TCN ≈ GRU** nesta escala de dados: não há sinal para preferir recorrência;
- **o melhor teste entre todos os 12 trials é de um trial com validação pior**
  (`w48_phys8`, 2,553 MW) — sinal precoce de que o ranking por validação não
  transporta para o período de teste.

### 5.3 Terceira rodada — `η_el` livre (`grid_bias.yaml`)

Três trials, 120 épocas, `η_el` identificado:

| Trial | λ | Val RMSE | Test RMSE | Viés (teste) | `η_el` | Inclinação |
|---|---|---|---|---|---|---|
| `etal_l2` | 2 | **2,309** | 3,447 | −2,92 | 0,956 | 4,036 (dentro) |
| `etal_l4` | 4 | 2,638 | 2,974 | −2,13 | 0,932 | 3,521 (**fora**) |
| `etal_l1` | 1 | 2,589 | 4,433 | −4,02 | 0,808 | 3,795 (dentro) |

O trial vencedor por validação é `etal_l2` — e é o único que combina validação,
viés e envelope. `etal_l4` tem o melhor teste e o menor viés, mas a inclinação
implícita cai para 3,52 GJ/t, abaixo do piso do envelope: a física deixou de
fechar. Escolher `etal_l4` pelo teste seria escolher o modelo que **piora a
propriedade que o trabalho quer demonstrar**.

### 5.4 O ganho de `η_el` é real ou ruído?

Como a validação do run final atinge o mínimo na época ~5, a seleção de
checkpoint é instável, e comparar runs isolados não é confiável. Foi feito um
estudo de 3 sementes (42, 43, 44), 150 épocas, mesma config:

| Variante | Val RMSE (média ± desvio) | Test RMSE (média ± desvio) |
|---|---|---|
| `η_el` fixo em 1,0 | 2,399 ± 0,062 | 3,850 ± 0,306 |
| `η_el` identificado | **2,371 ± 0,054** | **3,718 ± 0,300** |

A melhora aparece nas duas métricas, mas **é menor que o desvio entre
sementes**. Conclusão honesta: `η_el` identificado é uma melhora pequena e
consistente em sinal, não uma mudança de patamar; o valor identificado (0,96)
está perto de 1,0, ou seja, o dado não pede um boosting muito ineficiente — pede
um boosting **menos valorizado no regime de teste**, que é outra coisa.

---

## 6. Resultados da v0.6.0

Run final `c1067fcb3e97455688b88a579a1faae2`.

| Split | RMSE | MAE | Viés | MAPE | R² | Baseline OLS | Resíduo físico |
|---|---|---|---|---|---|---|---|
| treino | 1,959 | 1,321 | −0,092 | 2,85 % | 0,741 | 2,603 | 1,721 |
| validação | **2,309** | 1,694 | −0,216 | 3,49 % | 0,364 | 3,626 | 1,720 |
| teste | 3,447 | 3,063 | **−2,918** | 5,62 % | −1,884 | 6,006 | 1,905 |

(valores em MW; viés = PINN − medido)

Comparação com as versões anteriores no **teste**:

| Métrica | v0.1.0 | v0.5.0 | v0.6.0 |
|---|---|---|---|
| RMSE | 3,403 | 3,662 | 3,447 |
| Viés | −2,833 | −3,153 | **−2,918** |
| R² | −1,82 | −2,26 | **−1,88** |
| Resíduo físico | 1,299¹ | 1,984 | 1,905 |
| Inclinação implícita | 3,413 (fora) | 4,034 (dentro) | 4,036 (dentro) |
| Val RMSE | 2,528 | 2,315 | **2,309** |
| Redução vs. baseline | 43,1 % | 39,0 % | 42,6 % |

¹ não comparável: na v0.1 o `dT/dt` vinha de autograd sobre a temperatura
prevista; nas versões seguintes é a derivada medida.

A v0.6.0 recupera quase todo o terreno perdido pela v0.5.0 no teste (3,447 vs
3,403 da v0.1) mantendo o ganho estrutural (inclinação no envelope, derivada
medida) e melhora validação, viés, R² e resíduo físico em relação à v0.5.0. O
fato de a v0.1 ainda ter RMSE de teste ligeiramente menor é um artefato do
regime: ela era mais flexível para compensar o nível e não tinha restrição de
envelope a respeitar.

### 6.1 Parâmetros identificados

| Parâmetro | v0.5.0 | v0.6.0 | Interpretação |
|---|---|---|---|
| `η_c` a 1.150 °C | 0,495 | 0,495 | eficiência de combustão |
| `dη_c/dT` | −0,097/100 K | −0,100/100 K | perda de eficiência com temperatura de banho |
| `h_u` | 1.997 MJ/t | 1.997 MJ/t | entalpia útil por tonelada |
| `Q_0` inicial | 8,76 MW | 8,71 MW | perdas estruturais no início da série |
| deriva de `Q_0` | +1,409 MW/ano | +1,422 MW/ano | desgaste/fuligem |
| `η_el` | 1,0 (fixo) | **0,956** | fração da energia de boosting que entra no banho |
| inclinação `h_u/η_c` | 4,034 GJ/t | 4,036 GJ/t | dentro do envelope 3,6–6,6 |

A estabilidade de `η_c`, `h_u` e `Q_0` entre as duas versões é um bom sinal: a
identificação não é sensível à presença de `η_el`, e `η_el` convergiu para perto
de 1 sem puxar os outros parâmetros.

### 6.2 Recarga e integridade

`make test RUN_ID=c1067fcb3e97455688b88a579a1faae2` recarrega o pickle do MLflow,
remonta as janelas e reavalia o teste: **3,436 MW** contra 3,447 MW do treino
(0,3 % — ruído de ordem de redução). Run de recarga
`d7f600f9aae44ea49c789073143cda1e`.

A suíte de testes: **45/45** em ~2 s, run `6715c356ffe84de0be13ca64a827b65c`.

---

## 7. O viés de regime: anatomia e desfecho

Esta seção é o registro do problema que motivou a v0.6.0 e do motivo pelo qual ele
**não foi fechado por modelagem**.

### 7.1 Onde o erro está

Resíduo no teste (medido − previsto, positivo = subestimação), 2.389 janelas:

| Recorte | Resíduo médio | n |
|---|---|---|
| boosting **ligado** | **+3,08 MW** | 2.232 |
| boosting desligado | +0,56 MW | 157 |
| `P_B` = 0 | +0,74 MW | 133 |
| 0 < `P_B` ≤ 1 MW | −0,13 MW | 50 |
| 1 < `P_B` ≤ 3 MW | +3,10 MW | 2.200 |
| `P_B` > 3 MW | +10,53 MW | 6 |

Por mês: dez/2023 **+1,95**, jan/2024 **+2,28**, fev/2024 **+3,97 MW**. O viés
não é um offset constante — ele **cresce** ao longo do teste, junto com a fração
de tempo em boosting e com o pull.

### 7.2 O que o modelo aprendeu

A inclinação empírica `Q_NG ~ P_B` é **−1,64 MW/MW no treino** e **−3,28 na
validação**: mais boosting ⇒ menos gás, como esperado. No teste ela é **+0,96**:
mais boosting ⇒ *mais* gás.

Ou seja, o termo `−η_el·P_B` da equação (1) tem o sinal certo no treino e na
validação, e o sinal errado no teste. Nenhum valor de `η_el` corrige isso: para
o teste, o modelo precisaria de `η_el < 0`, fora de qualquer limite físico — e o
próprio `η_el` identificado só desceu até 0,96 porque a validação (onde o sinal
ainda é negativo) não sustenta menos que isso.

O agravante é que `P_B` no teste é **quase constante** (p50 = 1,80, p90 = 1,81
MW), enquanto no treino é bimodal em 0/3 MW. O modelo aprendeu a resposta a
"boosting ligado a 3 MW" e a extrapola para "1,8 MW" linearmente — mas o regime
de 1,8 MW do teste é justamente aquele em que o forno está puxando mais e
queimando mais.

### 7.3 Por que mais modelagem não resolve

Três tentativas foram feitas e medidas:

1. **`η_el` identificado** (v0.6.0): viés −3,15 → −2,92 MW (0,23 MW). Ganho
   real, mas 8 % do problema.
2. **λ maior** (`etal_l4`): viés −2,13 MW, mas inclinação 3,52 GJ/t **fora** do
   envelope — troca o viés pela plausibilidade física.
3. **Grade de λ com `η_el` livre**: nenhum trial combina viés baixo, validação
   baixa e envelope preservado; `etal_l2` é o melhor compromisso.

A razão é informacional, não arquitetural: **o desvio de nível do teste não está
representado em treino nem em validação**. Qualquer correção aprendida seria
aprendida do teste — vazamento. A validação, aliás, é um regime ainda mais
estranho que o teste (boosting a 3 MW em 98,8 % do tempo, `T_bath` 17 °C mais
frio), o que explica por que o melhor checkpoint é o da época 5: é o ponto em que
o modelo ainda não se especializou no regime de validação.

### 7.4 O desfecho correto

O viés é **um resultado**, não um bug pendente:

- a PINN é **42,6 % melhor que o baseline** no mesmo período, e o baseline erra
  na mesma direção e com o dobro da magnitude (+5,57 MW);
- a inclinação implícita e o resíduo físico são estáveis e plausíveis;
- o erro restante é **deslocamento de regime**, mensurável e previsível em
  magnitude, que deve ser tratado por protocolo de avaliação (origem rolante,
  §11.1) e não por ajuste no modelo.

Registrar isso explicitamente é preferível a escolher um modelo pelo teste e
reportar um número que não se reproduz no próximo período.

---

## 8. MLOps: rastreamento, artefatos e dados

### 8.1 MLflow

Experimento `pinn_gray_box` (`http://127.0.0.1:5000`), backend Postgres e
artefatos em S3/MinIO.

| Run | Papel | Tag |
|---|---|---|
| `4825b8346d3d458c87e7336ab820124e` | tuning v0.5, 1ª rodada (7 trials) | `stage=tuning` |
| `d427526147084a088c7868a1d1a85756` | tuning v0.5, 2ª rodada (5 trials) | `stage=tuning` |
| `69a712be700642259ecfa84fc54394ef` | run final v0.5.0 | `stage=final`, `version=v0.5.0` |
| `d1541370bacb429d9e573a409c710749` | recarga do run v0.5.0 | `stage=test` |
| `651b9601d78e4a9aba97dd68f8432e7f` | suíte na v0.5.0 | `stage=tests` |
| `72e981d6237e43de87d7e50c200b5d6e` | trial `etal_l1` | `version=v0.5.0` |
| `57a841912d2b40a499a9fbf79bcb35ec` | trial `etal_l2` | `version=v0.5.0` |
| `f0df7613b7fa478b8652327a66e4f02d` | trial `etal_l4` | `version=v0.5.0` |
| `c24e3b1af0cc483fb12df1da8a781695` | primeiro treino com `η_el` livre (150 ép.) | `stage=train`, `version=v0.5.0` |
| **`c1067fcb3e97455688b88a579a1faae2`** | **run final v0.6.0** | `stage=train`, `version=v0.6.0` |
| `d7f600f9aae44ea49c789073143cda1e` | recarga do run v0.6.0 | `stage=test`, `version=v0.6.0` |
| `6715c356ffe84de0be13ca64a827b65c` | suíte na v0.6.0 | `stage=tests` |

Cada run de treino registra:

- **config completa** (`config.json`, incluindo `data/window_length`,
  `model/backbone`, limites de `η_c`/`h_u`/`η_el`, `physics/derivative`);
- **métricas por época**: `loss_total`, `loss_data`, `loss_physics`,
  `loss_bounds`, `rmse_mw`, `eta_c`, `q0_mw`, `eta_el`,
  `implied_pull_slope_gj_per_t`, `implied_slope_in_envelope`;
- **métricas finais por split**: RMSE, MAE, viés, MAPE, R², RMSE do resíduo
  físico, RMSE do baseline e ganho percentual;
- **artefatos** em `evaluation/`: curvas de perda, previsto vs. medido,
  resíduos, paridade, sensibilidade a parâmetros,
  `test_predictions.csv` (com `d_temp_dt_measured_k_per_h`, `pull_tph`,
  `p_b_mw`, `boost_on`, `t_bath_measured_c`, `t_crown_measured_c`),
  `identified_parameters.json` e `run_summary.json`;
- **modelo + scaler** (pickle), permitindo `make test RUN_ID=...`.

### 8.2 DVC

Dados brutos e processados são versionados por DVC com remote S3/MinIO
(`.dvc/config`): `data/brutos/dataset.csv`, `data/processados/pinn_v1_dataset.parquet`
e as tabelas derivadas. `make setup` faz `uv sync` + `dvc pull`; `make data-push`
publica novas versões. O repositório guarda apenas os `.dvc`, então qualquer
número deste relatório é reproduzível a partir de um clone mais o remote.

---

## 9. Testes

```bash
make tests      # 45 casos, ~2 s
```

| Arquivo | Casos | O que garante |
|---|---|---|
| `test_data.py` | 11 | diferenças finitas (rampa exata, unidades K/h, **convergência quadrática** em senoide, cadência irregular, série curta), janelas (forma, stride, conteúdo escalado, alvo no último passo, **nunca cruzam split**) e embargo |
| `test_model.py` | 14 | entrada `[N,W,5]`, forward finito, resíduo usa a derivada **medida**, não existe saída de temperatura, a previsão usa o histórico, TCN e GRU, backbone inválido, `η_c` linear, `Q_0` com deriva, `η_el` como parâmetro aprendível e limitado, determinismo e queda de perda |
| `test_physics.py` | 10 | sinal/unidades do resíduo, termo de acumulação, posição de `P_B` e `ṁ`, diferenciabilidade em `Q_NG`, penalidades de bounds (η_c, h_u, **η_el**) |
| `test_envelope.py` | 7 | envelope 3,6–6,6 GJ/t, `h_u/η_c`, parâmetros de literatura dentro, v0.1 sinalizado fora, bordas inclusivas, `η_c(T)` e `Q_0` |
| `test_testreport.py` | 3 | contagem JUnit, relatório com falha, relatório verde |

Os dois testes que a especificação exigia estão em `test_data.py`:
`test_derivative_converges_quadratically_on_a_sinusoid` (reduz `dt` pela metade e
verifica erro ~4× menor) e `test_windows_never_cross_a_split_boundary`.

O relatório fica em `artifacts/test_reports/report.html` e no run
`6715c356ffe84de0be13ca64a827b65c`.

Não há teste de `train.py` nem dos gráficos: o loop é exercitado por treinos
reais e o determinismo é coberto indiretamente. É uma lacuna consciente (ver
§10).

---

## 10. Limitações

1. **Split único.** O teste cai num regime que treino e validação não contêm; a
   validação é, ela própria, um regime atípico. Nenhuma métrica deste relatório
   mede generalização temporal, e sim o desempenho num período específico.
2. **`C_p` fixo em 1.500 MJ/K.** É o parâmetro com maior efeito no resíduo e o
   único ainda imposto por completo. Identificá-lo (com prior forte) fecharia o
   balanço, mas aumenta o risco de confundir acumulação com perdas.
3. **`η_el` só é identificável se a relação boosting↔gás for estável**, o que não
   ocorre entre validação e teste (§7.2). O valor 0,956 deve ser lido como "o
   treino+validação não sustentam η_el < 0,95", não como uma eficiência medida.
4. **Campo receptivo de 15 amostras** (7,5 h) no TCN padrão, menor que a janela de
   48. A janela maior ajuda, mas não é lida inteira.
5. **Sem incerteza.** Saídas pontuais; não há intervalo de confiança nos
   parâmetros identificados nem incerteza epistêmica nas previsões.
6. **`dT/dt` herda ruído do termopar.** A mediana móvel reduz, mas a variância da
   derivada cresce com `1/dt`.
7. **Bandas de termopar por tercis** assumem ordenação relativa estável dos
   sensores — sensível a troca/calibração.
8. **Runs da v0.1.0 não são recarregáveis** por `make test` (arquitetura e
   `state_dict` mudaram); os números da v0.1 vêm dos runs originais.

---

## 11. Próximos passos

1. **Validação com origem rolante (prioridade máxima).** Re-treinar em janelas
   *walk-forward* com purga, de modo que cada período de teste seja precedido por
   treino que inclua regimes semelhantes. Isso mede o que interessa — desempenho
   no próximo trimestre — e daria ao `η_el` uma chance real de ser identificado
   (o regime de boosting entraria no treino).
2. **Covariável de regime explícita.** Um indicador lento de estado (pull médio
   de 24 h, fração de boosting na janela, `T_bath` relativo à média móvel) pode
   tornar o nível identificável sem violar a causalidade.
3. **Identificar `C_p`** com prior em torno de 1.500 MJ/K e limite estreito,
   verificando se o envelope de inclinação se mantém.
4. **Seleção multiobjetivo.** Escolher checkpoint por validação **e** plausibilidade
   (`implied_slope_in_envelope`) em vez de só RMSE, já que o ranking por validação
   não transporta para o teste (visto em `w48_phys8`).
5. **Incerteza.** *Ensemble* de sementes ou *last-layer Laplace* para intervalos
   de predição; barato no tamanho atual do modelo.

---

## 12. Sobre as citações

O texto original deste relatório usava marcadores numéricos (`[5]`, `[22]`,
`[30]`, `[31]`, …) remetendo à bibliografia do documento de pesquisa do projeto.
**Essa bibliografia não está versionada neste repositório** — não há `.bib`, lista
de referências nem PDF em `docs/`. Por isso, neste relatório:

- os marcadores numéricos foram **removidos do corpo** e as afirmações que
  dependiam deles foram reescritas de forma verificável ou explicitamente
  marcadas como externas;
- toda afirmação quantitativa que aparece no texto pode ser rastreada a um
  arquivo ou run deste repositório (tabela abaixo).

### 12.1 Afirmações que exigem referência externa

| Afirmação no texto | Natureza | Status |
|---|---|---|
| consumo específico típico de fornos float de 5–7,25 GJ/t (§2) | literatura de processo | **externa**, não verificável aqui; o envelope 3,6–6,6 GJ/t é o critério usado no código |
| forma do gray-box estacionário (Eq. 2) | artigo gray-box do projeto | **externa**; a implementação correspondente está em `evaluate.py` (baseline OLS) e `physics.py` |
| envelope de plausibilidade 3,6–6,6 GJ/t | literatura + decisão do projeto | **parametrizada** em `physics.py::PULL_SLOPE_ENVELOPE_GJ_PER_T` |
| separação coroa/banho por tercis de termopares | critério do artigo | **implementada** em `data.py`; a justificativa original é externa |
| PINNs e treino com restrições físicas | literatura de ML | **externa**; a implementação é deste repositório |

Ao publicar o relatório fora do repositório, essas cinco linhas precisam receber
as referências bibliográficas correspondentes. Nenhum número deste documento
depende delas.

### 12.2 Referências internas verificáveis

| Referência | Onde |
|---|---|
| Dataset de modelagem (16.275 amostras) | `data/processados/pinn_v1_dataset.parquet.dvc` |
| Dados brutos (121.435 linhas) | `data/brutos/dataset.csv.dvc` |
| Equação do balanço e envelope | `src/pinn_gray_box/physics.py` |
| Janelas, loop de treino, seleção | `src/pinn_gray_box/train.py` |
| Baseline OLS e artefatos | `src/pinn_gray_box/evaluate.py` |
| Configuração final | `configs/base.yaml` |
| Runs e métricas citadas | MLflow, experimento `pinn_gray_box` (§8.1) |
| Suíte de testes | `tests/`, relatório em `artifacts/test_reports/report.html` |

---

## 13. Correções aplicadas ao relatório original

O documento recebido continha imprecisões que foram corrigidas nesta versão:

| Onde | Original | Correto |
|---|---|---|
| contagem de parâmetros | 44 | **9.063** no total (a v0.1 tinha 8.839; "44" não corresponde a nenhum run) |
| contagem de testes | 27 | **45** (eram 42 na v0.5.0; 3 foram adicionados com `η_el`) |
| backbone | LSTM | **GRU** (`gru_hidden = 48`); não existe LSTM no código |
| ganho vs. baseline | 43,1 % | **42,6 %** na v0.6.0 (43,1 % é o número da v0.1.0; a v0.5.0 era 39,0 %) |
| viés da v0.1 | −3,00 MW | **−2,833 MW** (run `7e246d522bef4bfd847c79ffb2d4896a`) |
| "eliminou o erro de reconstrução de temperatura" | eliminação total | **reduziu a dependência**, mas o resíduo físico subiu de 1,299 para 1,984 MW ao trocar autograd por derivada medida — os números não são comparáveis, e a afirmação de eliminação é falsa |
| `η_el` "fixo por construção" | fixo em 1,0 | **identificado** na v0.6.0, com limites [0, 1] |
