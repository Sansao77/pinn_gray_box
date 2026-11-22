# Arquitetura — PINN gray-box v1

Este documento descreve **como o modelo está montado**: o que veio do artigo
gray-box, o que foi acrescentado para virar uma PINN, como os dados entram, quais
equações a rede precisa satisfazer e por que cada peça existe. O treinamento, os
resultados e os testes estão em [`treinamento_resultados.md`](treinamento_resultados.md).

Versão: `0.1.0` — primeira versão, deliberadamente pequena e interpretável.

---

## 1. Objetivo da v1

O artigo gray-box identifica o consumo de gás do forno float com um balanço
**estacionário** e um punhado de parâmetros globais (`η_c`, `Q_0`, inclinação de
pull `h_u`). Esse modelo é transparente, mas não representa transientes: qualquer
mudança de regime (boosting, parada de pull, variação de composição) aparece como
erro.

A v1 testa uma hipótese específica:

> Uma rede neural pequena, obrigada a respeitar o **balanço diferencial** de
> energia do forno, aprende o `Q̂_NG` melhor que o gray-box estacionário e
> **continua interpretável** — os parâmetros físicos identificados (`η_c(T)`,
> `h_u`, `Q_0(t)`) precisam sair da faixa plausível da literatura.

Se essa hipótese não se sustentar, o esforço de v2 muda de direção. Por isso a v1
prioriza estrutura explícita e rastreabilidade (MLflow) em vez de capacidade.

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

Todos os termos em MW (`C_p·dT/dt` em MJ/K × K/h ÷ 3600). A rede não resolve a
EDO: ela **prevê** `Q̂_NG` e `T̂_bath`, e o resíduo de (1) vira termo de perda.
A derivada `dT/dt` sai de `torch.autograd.grad` em relação à coluna de tempo — é
o que caracteriza a PINN e o que obriga a rede a produzir uma trajetória de
temperatura fisicamente coerente, não apenas um ajuste ponto a ponto.

Consequência de projeto: `T_bath` é uma **segunda saída** da rede. Sem ela não
existe `dT/dt` diferenciável.

### Parâmetros dinâmicos

O artigo usa constantes; a especificação da v1 pede dependência explícita:

| Parâmetro | Forma | Interpretação |
|---|---|---|
| `η_c(T)` | `η_c,base + η_c,slope · (T_bath − 1150)/100` | eficiência de combustão caindo com temperatura de banho |
| `Q_0(t)` | `softplus(q0_raw) + q0_trend · t[anos]` | perdas estruturais com deriva lenta (desgaste de refratário, fuligem em regenerador) |
| `h_u` | escalar aprendível | entalpia útil por tonelada de vidro |

`η_c` e `h_u` ficam **sem clamp**: os limites são impostos por penalidade ReLU
(seção 4). Assim o valor identificado é inspecionável — se o modelo quiser sair da
faixa, a perda acusa, em vez de o `clamp` esconder o problema.

---

## 3. Dados e features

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

### Entradas (5)

| Feature | Origem | Papel |
|---|---|---|
| `t_hours` | horas desde o início | tendência e `dT/dt` |
| `pull_tph` | `extraction_ton` / 24 | carga térmica de saída |
| `p_b_mw` | `boost_me_kw + boost_hs_kw` | energia elétrica injetada |
| `t_crown_c` | mediana do terço mais quente dos termopares | perda pela coroa |
| `t_bath_c` | mediana do terço mais frio dos termopares | estado térmico do banho |

A separação coroa/banho por tercis das medianas reproduz o critério do artigo (não
é uma escolha arbitrária de sensor): coroa = termopares mais quentes, banho = mais
frios.

### Alvos

- `q_ng_mw = gas_nm3h · LHV · 4,1868 / 3600 / 1000` — potência de gás (MW);
- `t_bath_c` — usado tanto como feature quanto como alvo de reconstrução.

Sanidade do pipeline: SNCG recalculado = 1.423,7 kcal/kg contra 1.425,0 da tag
oficial (0,09% de desvio). Qualquer erro de unidade no gás apareceria aqui.

Normalização: `Standardizer` (z-score) ajustado **só no treino** e serializado
junto do modelo. `t_hours` mantém a escala em horas para que a derivada
autograd volte em K/h sem constantes mágicas.

---

## 4. Estrutura do modelo

```
entradas (5, normalizadas)
        │
   MLP tanh [32, 32]          ← backbone compartilhado
        ├── head_q → Q̂_NG  (z-score → MW)
        └── head_t → T̂_bath (z-score → °C) ──autograd──▶ dT/dt
                                                          │
   η_c(T), Q_0(t), h_u ────────────────────────────────────┤
                                                          ▼
                                    resíduo de (1)  → L_physics
```

- **Backbone**: MLP `tanh`, 3 camadas de 64 neurônios no modelo final
  (8.839 parâmetros), Xavier uniforme, bias zero. `configs/base.yaml` traz 32×32
  como padrão econômico; o grid escolheu a variante wide por validação (ver doc de
  treinamento). Redes nessa faixa de tamanho treinam em segundos em CPU.
- **Duas cabeças lineares**: `Q̂_NG` e `T̂_bath`, ambas normalizadas por buffers
  (`q_mean`, `q_std`, `t_mean`, `t_std`) registrados no `state_dict`, então o
  checkpoint carrega a normalização junto.
- **Cinco parâmetros físicos**: `eta_c_base`, `eta_c_slope`, `h_u`, `q0_raw`
  (softplus garante `Q_0 > 0`), `q0_trend`. Inicializados em valores de
  literatura: `η_c = 0,45`, `h_u = 2000 MJ/t`, `Q_0 = 8 MW`.
- **Autograd**: `dT/dt` vem do gradiente da soma de `T̂` em relação à feature 0,
  desfazendo o z-score (`· t_std / t_scale_h`). `create_graph=True` é obrigatório:
  a derivada é usada dentro da perda e precisa ser diferenciável outra vez.

### Perdas

| Termo | Fórmula | Peso padrão |
|---|---|---|
| `L_data` | MSE normalizado de `Q̂_NG` e `T̂` | 1 |
| `L_physics` | média do quadrado do resíduo de (1) / `q_std²` | `λ_physics = 2` |
| `L_bounds` | `ReLU(0,30−η_c)/0,30 + ReLU(η_c−0,60)/0,60 + idem para h_u ∈ [1500, 3000]` | `λ_bounds = 1` |
| `L_temp` | consistência suave de `T̂` com a temperatura medida | `λ_temp = 0,2` |

`L_total = L_data + λ_physics·L_physics + λ_bounds·L_bounds + λ_temp·L_temp`

O resíduo é normalizado por `q_std²` e as violações de bound são divididas pelos
próprios limites, senão `λ` misturaria unidades (MW², adimensional, MJ/t) e o
ajuste de um peso quebraria os outros termos.

---

## 5. Mapa dos módulos

| Arquivo | Responsabilidade |
|---|---|
| `config.py` | dataclasses de configuração, merge de overrides, validação |
| `data.py` | limpeza, features físicas, bandas de termopar, `Standardizer`, split temporal |
| `physics.py` | `balance_residual` (Eq. 1) e `bounds_penalty` |
| `model.py` | `PINNGrayBox`: MLP + cabeças + parâmetros físicos + autograd |
| `train.py` | tensores, loop de treino, seleção por validação, avaliação |
| `evaluate.py` | baseline OLS gray-box, métricas, artefatos de avaliação |
| `plots.py` | curvas de perda, previsto vs. medido, resíduos, sensibilidade, paridade |
| `tracking.py` | `RunLogger` (MLflow + no-op), log/carregamento do modelo |
| `cli.py` | `prepare`, `train`, `tune`, `test` |

O fluxo é unidirecional: `data → model/physics → train → evaluate → tracking`. Nada
em `physics.py` ou `model.py` importa MLflow, o que mantém o núcleo testável sem
servidor.

---

## 6. Decisões e alternativas descartadas

**Não é um neural ODE.** Um solver de EDO acoplado daria trajetórias exatas, mas
exige integração sequencial (lenta) e um modelo de estado completo, que a v1 não
tem. A escolha foi prever `T̂` e penalizar a derivada — o "gradiente da física"
entra como regularizador, não como restrição dura.

**`h_u` sem clamp.** Ver seção 2: limites via penalidade, para que o valor
identificado seja auditável.

**Learning rate separado para parâmetros físicos** (`physics_lr_multiplier = 50`).
Os cinco escalares recebem gradientes ordens de grandeza menores que os pesos da
rede (agem amostra a amostra num termo suave). Sem o multiplicador, `h_u` ficava
congelado no valor inicial — efeito observado e corrigido.

**Split cronológico com embargo.** Split aleatório vazaria estado térmico entre
treino e teste (autocorrelação de horas), inflando as métricas.

**Modelo salvo em `pickle`.** O `forward` recebe um dicionário de grandezas
físicas e usa autograd, então o formato `pt2` do MLflow exigiria `input_example`
artificial e travaria o grafo. `pickle` preserva o comportamento exato.

---

## 7. Limitações estruturais da v1

- **Capacidade baixa por escolha**: ~9 mil parâmetros não representam histerese
  nem dinâmica de ordem superior; o termo `C_p·dT/dt` é a única memória do
  modelo.
- **`T_bath` reconstruído, não medido**: o erro de `T̂` entra direto na derivada e
  portanto no resíduo. Em janelas com termopar ruidoso, `L_physics` fica otimista.
- **`C_p` e `η_el` fixos** (1500 MJ/K e 1,0), herdados do artigo; não são
  identificados nesta versão.
- **Bandas de termopar por tercis** assumem que a ordenação relativa dos sensores
  não muda — razoável, mas sensível a troca/calibração de termopar.
- **Sem incerteza**: as saídas são pontuais; não há quantificação de incerteza
  epistêmica nem intervalo de confiança nos parâmetros identificados.
