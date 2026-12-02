# Arquitetura — PINN gray-box v0.7.0

Este documento descreve **como o modelo está montado**: o que veio do artigo
gray-box, o que foi acrescentado para virar uma PINN, como os dados entram, quais
equações a rede precisa satisfazer e por que cada peça existe. O treinamento, os
resultados e os testes estão em [`treinamento_resultados.md`](treinamento_resultados.md).

Versão: `0.7.0` — backbone temporal, temperatura do banho **medida** no balanço,
`η_el` identificado, validação **walk-forward** purgada e ensemble de sementes.
As três mudanças de modelo opcionais da v0.7.0 (descritores de regime, `C_p`
identificado, seleção multiobjetivo) estão implementadas e foram medidas; não
melhoraram o resultado e ficaram **desligadas** na configuração final. Resultados
em [`treinamento_resultados.md`](treinamento_resultados.md) §9 e
[`relatorio_tecnico.md`](relatorio_tecnico.md) §11.

---

## 1. O que mudou da v0.1.0 para cá

A v0.1.0 mostrou que a hipótese vale a pena: RMSE de teste 43,1% abaixo do
baseline OLS e inclinação de pull implícita em 3,41 GJ/t, perto do envelope
teórico de 3,6–6,6 GJ/t. Também expôs duas limitações **estruturais**, e é
exatamente isso que a v0.5.0 atacou:

| Limitação na v0.1.0 | Consequência | Mudança na v0.5.0 |
|---|---|---|
| `T̂_bath` era uma segunda saída da rede e `dT/dt` vinha de `autograd` | o erro de reconstrução da temperatura inflava `L_physics` | `T_bath` **medido** e `dT/dt` por diferenças finitas na série; sem cabeça de temperatura |
| MLP ponto a ponto (~9 mil parâmetros) | nenhuma memória além de `C_p·dT/dt` instantâneo; sem histerese térmica | janelas deslizantes de 48 amostras e backbone temporal causal (TCN ou GRU) |

O alvo continua o mesmo — prever `Q̂_NG` —, mas agora o resíduo do balanço só
pode errar por causa do gás, não por causa da temperatura.

---

## 2. Do gray-box do artigo para a PINN

O artigo escreve o balanço em regime permanente e resolve para a potência de gás:

```
Q_NG = [ Q_0 + h_u · ṁ − η_el · P_B ] / η_c
```

A PINN precisa da forma **transiente**, porque o dado é uma série temporal e o
banho térmico acumula energia:

```
C_p · dT_bath/dt = η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ        (1)
```

Todos os termos em MW (`C_p·dT/dt` em MJ/K × K/h ÷ 3600). O resíduo de (1) é a
perda física:

```
L_physics = (1/N) Σ | C_p · dT_bath,medido/dt
                       − [ η_c(T) · Q_NG + η_el · P_B − Q_0(t) − h_u · ṁ ] |² / q_std²
```

### `dT/dt` medido, não reconstruído

`dT_bath,medido/dt` é calculado com `numpy.gradient` sobre a série de termopar
**do próprio split** (diferenças centrais no interior, unilaterais nas pontas),
em K/h:

```python
finite_difference_per_hour(t_bath_c, t_hours)   # -> K/h
```

Isso é uma escolha central da v0.5.0:

- o resíduo passa a ser uma função apenas de `Q̂_NG` (e dos parâmetros físicos),
  então o gradiente de `L_physics` não empurra a rede a "explicar" a temperatura;
- o erro de truncamento é O(dt²) e é testado (`tests/test_data.py`): numa senoide
  de 24 h, cada metade do passo reduz o erro ~4×;
- não existe mais `autograd` no caminho físico, o que também deixa o `forward`
  mais barato.

O preço: a derivada herda o ruído do termopar (mitigado pela mediana móvel de 5
amostras no `data.py`) e não é diferenciável em relação aos pesos — o que é
irrelevante, já que ela é um dado de entrada.

### Parâmetros dinâmicos

| Parâmetro | Forma | Interpretação |
|---|---|---|
| `η_c(T)` | `η_c,base + η_c,slope · (T_bath − 1150)/100` | eficiência de combustão caindo com temperatura de banho |
| `Q_0(t)` | `softplus(q0_raw) + q0_trend · t[anos]` | perdas estruturais com deriva lenta (desgaste de refratário, fuligem em regenerador) |
| `h_u` | escalar aprendível | entalpia útil por tonelada de vidro |
| `η_el` | escalar aprendível, limitado a [0, 1] | fração da energia de boosting que entra no banho (desde a v0.6.0; antes fixo em 1,0) |
| `C_p` | constante 1.500 MJ/K; **opcionalmente** `nn.Parameter` em [1200, 1800] | capacidade térmica do banho. Identificá-la (`model.identify_cp`) moveu o valor <0,3 % e não mudou métrica alguma: o termo de acumulação é pequeno frente ao ruído do termopar |

`η_c` e `h_u` ficam **sem clamp**: os limites são impostos por penalidade ReLU
(seção 5). Assim o valor identificado é inspecionável. `η_el` é `nn.Parameter`
inicializado em 1,0 e limitado por penalidade a [0, 1] — a restrição é física
(não existe eficiência negativa nem acima de 100 %), não um ajuste.

---

## 3. Dados, janelas e splits

`data/brutos/dataset.csv` (121.435 linhas brutas, 90 colunas de tags) é reduzido a
amostras de 30 min entre 2022-11-01 e 2024-02-21:

- reamostragem 30 min e interpolação limitada a 2 h;
- descarte de linhas com `extraction_ton` ausente (cobertura ~30,6%), que é o que
  define `ṁ`;
- filtros de plausibilidade: LHV ∈ [7000, 10500] kcal/Nm³, pull ∈ [200, 1500] t/d,
  temperaturas ∈ [200, 1750] °C, `Q_NG ≥ 5 MW`;
- suavização de 5 amostras nas temperaturas de termopar;
- deduplicação temporal.

Resultado: **16.275 amostras**, split cronológico 70/15/15 com embargo de 6
amostras (3 h) nas fronteiras → 11.392 / 2.435 / 2.436.

### Entradas (5 features por passo)

| Feature | Origem | Papel |
|---|---|---|
| `t_hours` | horas desde o início | tendência e taxa temporal |
| `pull_tph` | `extraction_ton` / 24 | carga térmica de saída |
| `p_b_mw` | `boost_me_kw + boost_hs_kw` | energia elétrica injetada |
| `t_crown_c` | mediana do terço mais quente dos termopares | perda pela coroa |
| `t_bath_c` | mediana do terço mais frio dos termopares | estado térmico do banho |

A separação coroa/banho por tercis das medianas reproduz o critério do artigo (não
é uma escolha arbitrária de sensor).

### Janelas deslizantes

Cada amostra de treino é uma janela `(window_length, 5)`, com
`window_length = 48` (24 h) e `stride = 1` — valor vencedor do tuning, também
usado em `configs/base.yaml`; as rodadas testaram 24 (12 h) e 48 antes de fixar:

```
x[b] = features[t−47 … t]        →  rede  →  Q̂_NG(t)
```

- a janela é **causal**: o alvo é a potência do último passo, então nenhum passo
  futuro entra na predição;
- as janelas são construídas **dentro de cada split** (`make_windowed_tensors`
  recebe só o bloco); as primeiras `window_length−1` linhas de val/teste são
  aquecimento e não são avaliadas, portanto nenhuma janela atravessa a fronteira
  treino→validação→teste;
- o embargo de 3 h entre blocos continua valendo, redundante mas barato;
- dentro de um mesmo split as janelas se sobrepõem — isso é o esperado, e não
  vaza informação entre splits.

Alvos e diagnóstico ficam no **último passo** da janela: `q_ng_mw`, `t_bath_c`,
`pull_tph`, `p_b_mw`, `t_years` e `d_temp_dt`. `Tensors.row_index` guarda a linha
de origem de cada janela, e é isso que permite alinhar predições, baseline e
figuras com o frame original.

### Descritores de regime (opcional, v0.7.0)

Com `data.regime_features: true` três agregados causais da própria janela são
anexados como canais constantes (`data.regime_window_features`):

| Canal | Definição | Faixa |
|---|---|---|
| `boost_fraction` | fração da janela com `P_B > 0,5 MW` | [0, 1] |
| `pull_relative` | `pull(fim) / média(pull na janela) − 1` | [−1, 1] |
| `t_bath_relative_10k` | `(T_bath(fim) − média na janela) / 10 K` | [−3, 3] |

Todos são O(1) e não precisam de segundo scaler. Cada agregado usa apenas
amostras até o fim da janela, então a causalidade é preservada mesmo com o canal
repetido em todos os passos.

**Não são usados na configuração final.** A ablação (`configs/grid_v07.yaml`)
mostrou piora de 2,31 → 2,50 MW na validação e de 3,45 → 3,67 MW no teste, e de
3,15 → 3,69 MW no walk-forward. Como canais constantes, o TCN quase não os utiliza;
ficam como opção para uma cabeça separada (ver §6).

Normalização: `Standardizer` (z-score) ajustado **só no treino** e serializado
junto do modelo.

---

## 4. Estrutura do modelo

```
janela (24 × 5, normalizada; 24 × 8 com regime_features)
        │
   backbone temporal causal           ← config.model.backbone
        │   tcn: 3 blocos dilatados (d = 1, 2, 4), 32 canais, kernel 3
        │   gru: 1 camada, 48 unidades
        ▼
   representação do último passo
        │
   MLP tanh [32, 32]  →  head_q → Q̂_NG (z-score → MW)

   η_c(T), Q_0(t), h_u ──────┐
   dT_bath,medido/dt (dado) ─┴─▶ resíduo de (1) → L_physics
```

- **TCN causal**: cada bloco é `pad(left) → Conv1d(dilatada) → tanh` com conexão
  residual 1×1. O padding é só à esquerda, então a convolução nunca olha o futuro.
  Com 3 blocos e kernel 3, o campo receptivo é 15 amostras (7,5 h) — dentro da
  janela de 48, que é muito maior que ele.
- **GRU causal**: alternativa recorrente (`gru_hidden = 48`), usada no grid para
  comparar memória convolucional e recorrente.
- **Cabeça**: MLP `tanh` [32, 32] + linear, ~9 mil parâmetros no total (mesma
  ordem da v0.1.0 — a capacidade extra vem da janela, não de largura).
- **Buffers**: `q_mean`/`q_std` no `state_dict`; o checkpoint carrega a
  normalização junto.
- **Seis parâmetros físicos**: `eta_c_base`, `eta_c_slope`, `h_u`, `q0_raw`
  (softplus garante `Q_0 > 0`), `q0_trend` e `eta_el`, inicializados em
  `η_c = 0,45`, `h_u = 2000 MJ/t`, `Q_0 = 8 MW`, `η_el = 1,0`.

### Perdas

| Termo | Fórmula | Peso padrão |
|---|---|---|
| `L_data` | MSE normalizado de `Q̂_NG` no último passo | 1 |
| `L_physics` | média do quadrado do resíduo de (1) / `q_std²` | `λ_physics = 2` |
| `L_bounds` | `ReLU(0,30−η_c)/0,30 + ReLU(η_c−0,60)/0,60 + idem para h_u ∈ [1500, 3000] + idem para η_el ∈ [0, 1]` | `λ_bounds = 1` |

`L_total = L_data + λ_physics·L_physics + λ_bounds·L_bounds`

`λ_temp` e a perda de temperatura **deixaram de existir**: não há `T̂` para
comparar. O resíduo é normalizado por `q_std²` e as violações de bound são
divididas pelos próprios limites, senão `λ` misturaria unidades.

---

## 5. Mapa dos módulos

| Arquivo | Responsabilidade |
|---|---|
| `config.py` | dataclasses de configuração, merge de overrides, `prune_payload` para runs antigas |
| `data.py` | limpeza, features físicas, bandas de termopar, `Standardizer`, `finite_difference_per_hour`, split temporal |
| `physics.py` | `balance_residual` (Eq. 1), `bounds_penalty`, envelope de pull |
| `model.py` | `PINNGrayBox`: backbones TCN/GRU + cabeça + parâmetros físicos |
| `train.py` | `make_windowed_tensors`, loop de treino, seleção de checkpoint (`val_loss`/multiobjetivo), avaliação |
| `evaluate.py` | baseline OLS gray-box, métricas, artefatos de avaliação |
| `plots.py` | curvas de perda, previsto vs. medido, resíduos, sensibilidade, paridade |
| `tracking.py` | `RunLogger` (MLflow + no-op), log/carregamento do modelo |
| `walkforward.py` | folds de origem expansiva com purga, fatiamento e resumo (v0.7.0) |
| `uncertainty.py` | média/desvio/quantis, cobertura, CRPS e resumo de parâmetros do ensemble, só NumPy (v0.7.0) |
| `cli.py` | `prepare`, `train`, `tune`, `test`, `walkforward`, `ensemble` |

O fluxo é unidirecional: `data → model/physics → train → evaluate → tracking`. Nada
em `physics.py` ou `model.py` importa MLflow, o que mantém o núcleo testável sem
servidor. O walk-forward reutiliza o mesmo `train()` por fold, com scaler e
janelas refeitos dentro de cada fold; o ensemble reutiliza o mesmo `train()` por
semente. A aritmética dos dois fica em módulos sem torch (só os folds) e sem
torch (incerteza), testável sem treinar.

---

## 6. Decisões e alternativas descartadas

**Janela causal com alvo no último passo**, em vez de previsão de toda a janela.
Prever todos os passos daria mais sinal por janela, mas acoplaria o alvo a
contextos de treino que a avaliação não tem (o início de cada split) e complicaria
o alinhamento com o baseline. Um alvo por janela mantém a métrica comparável.

**TCN antes de neural ODE.** A especificação permitia TCN, LSTM/GRU ou neural ODE.
Um ODE acoplado exigiria integração sequencial e um estado físico completo (massa,
composição, regeneradores) que o dataset não tem — o modelo seria mais caro e não
mais identificável. O TCN entrega memória de 7,5 h com convoluções baratas em CPU;
a GRU fica no grid como contraponto recorrente.

**`dT/dt` por diferenças finitas, não spline.** `numpy.gradient` é exato em rampas,
converge O(dt²) e não introduz nós/suavização extra além da mediana móvel já
aplicada. Uma spline suavizada só se justificaria com cadência irregular severa.

**Sem clamp em `η_c`, `h_u` e `η_el`**: limites via penalidade, para que o valor
identificado seja auditável.

**`η_el` identificado em vez de fixo (v0.6.0).** Fixar `η_el = 1,0` equivale a
afirmar que toda a energia elétrica de boosting entra no vidro — uma hipótese do
artigo, não uma medição. Com o parâmetro livre, o dado escolhe: convergiu para
0,956. O diagnóstico que motivou a mudança (e o motivo de ela não fechar o viés
de regime) está em [`treinamento_resultados.md`](treinamento_resultados.md) §6.

**Learning rate separado para parâmetros físicos** (`physics_lr_multiplier = 50`).
Os escalares físicos recebem gradientes ordens de grandeza menores que os pesos da
rede. Sem o multiplicador, `h_u` ficava congelado no valor inicial — efeito
observado e corrigido na v0.1.0, mantido aqui.

**Split cronológico com embargo.** Split aleatório vazaria estado térmico entre
treino e teste (autocorrelação de horas), inflando as métricas.

**Walk-forward purgado como leitura principal (v0.7.0).** O split único mede um
período; não mede generalização. Os folds de origem expansiva (~50 % de treino
mínimo, 4 blocos de validação+teste, purga de 3 h, scaler refeito por fold) dão
média e desvio entre períodos e mostram que o viés de −2,9 MW do split fixo é uma
*draw*, não uma propriedade do modelo. Adotado como protocolo; o número do split
fixo continua reportado para comparabilidade histórica.

**Descritores de regime rejeitados (v0.7.0).** Os três agregados causais foram
implementados, testados e ablacionados. Como canais constantes eles não são
usados pelo TCN e apenas adicionam variância. Ficam disponíveis
(`data.regime_features`) para uma variante que os injete na cabeça ou condicione
`η_el` ao regime.

**`C_p` identificado rejeitado (v0.7.0).** Implementado como `nn.Parameter` com
bounds [1200, 1800] e penalidade relativa. Moveu 3 MJ/K em 120 épocas e produziu
métricas idênticas: o termo `C_p·dT/dt` é pequeno e confundível com `Q_0` neste
dataset. Fica desligado, com o prior de 1,5 GJ/K.

**Seleção multiobjetivo disponível, não padrão.** O score soma 0,5 MW a
checkpoints fora do envelope de inclinação. Na série atual todos os checkpoints
estão dentro, então o score é o próprio RMSE; fica como guarda para runs em que a
plausibilidade esteja em jogo.

**Ensemble de sementes como média, não como intervalo.** Cinco seeds melhoram a
predição pontual (RMSE 3,31 contra 3,35 do membro médio) mas cobrem apenas 7,4 %
do intervalo nominal de 90 %: a variância entre sementes não representa o erro de
regime. É usado como média robusta e sinal de priorização, jamais como barra de
erro.

**Modelo salvo em `pickle`.** O `forward` recebe um dicionário de grandezas
físicas, então o formato `pt2` do MLflow exigiria `input_example` artificial.
`pickle` preserva o comportamento exato.

---

## 7. Limitações conhecidas da v0.7.0

- **`C_p` fixo em 1.500 MJ/K**, e a tentativa de identificá-lo mostrou que o dado
  não contém informação para isso: o parâmetro ficou inerte e confundível com
  `Q_0`. Fechar o balanço exige excitação térmica ou medição de massa, não um
  bound mais largo.
- **`η_el` só é identificável se a relação boosting↔gás for estável**, o que não
  vale entre validação e teste (a inclinação OLS `Q_NG ~ P_B` muda de −3,28 para
  +0,96 MW/MW). No walk-forward ele varia de 0,63 a 0,95 entre folds; o 0,956 do
  run final é um limite superior, não uma eficiência medida.
- **O regime continua assimétrico mesmo no walk-forward**: no fold 0 o treino tem
  10,3 % de tempo em boosting e o teste 95,5 %. Os folds dão uma distribuição de
desempenho, não um treino representativo.
- **A incerteza não está calibrada**: o intervalo de 90 % do ensemble cobre 7,4 %
  das observações, porque o erro dominante é de regime, não de inicialização.
- **`dT/dt` herda o ruído do termopar**: a mediana móvel reduz, mas não elimina;
  a variância da derivada cresce com `1/dt`.
- **Campo receptivo de 15 amostras** no TCN padrão: só 7,5 h de contexto chegam
  à predição, mesmo com janela de 24 h — a janela maior ajuda porque desloca o
  alinhamento da fase, não porque toda ela é lida. Aumentar dilatações/camadas é
  o caminho.
- **Bandas de termopar por tercis** assumem que a ordenação relativa dos sensores
  não muda — razoável, mas sensível a troca/calibração de termopar.
- **Incerteza só por ensemble de sementes**, e subcalibrada (cobertura 7,4 %).
  Não há intervalo de confiança nos parâmetros identificados; entre sementes,
  duas de cinco caem fora do envelope de inclinação.
- **Runs da v0.1.0 não são recarregáveis** por `make test RUN_ID=...`: a
  arquitetura e o `state_dict` mudaram. O `cmd_test` ignora chaves de config que
  não existem mais (`prune=True`), mas os pesos antigos não encaixam no modelo
  novo.
