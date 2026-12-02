# Relatório científico — PINN gray-box (v0.7.0)

Relatório em LaTeX/Overleaf do projeto `pinn_gray_box`, construído a partir dos
resultados existentes. Nenhum número foi inventado: cada valor rastreia a um run,
a um arquivo de `report/data/` ou à documentação em `docs/`.

- **PDF compilado:** `output/report.pdf`
- **Fonte principal:** `main.tex`
- **Documentos de origem:** `../docs/relatorio_tecnico.md`,
  `../docs/treinamento_resultados.md`, `../docs/arquitetura.md`

## Estrutura

```text
report/
├── main.tex                  # preâmbulo, título, abstract e \input das seções
├── README.md                 # este arquivo
├── references.bib            # bibliografia (apenas referências verificáveis)
├── sections/
│   ├── introduction.tex      # contexto, problema, objetivo, contribuições
│   ├── methodology.tex       # dados, fluxo, modelos, hiperparâmetros, métricas
│   ├── results.tex           # split fixo, parâmetros, walk-forward, ensemble, ablação
│   ├── conclusion.tex        # síntese, limitações, trabalhos futuros
│   └── appendix.tex          # grids, anatomia do viés, membros, figuras, runs
├── assets/
│   └── figures/
│       ├── metrics/          # figuras originais do run final (copiadas sem edição)
│       ├── experiments/      # curvas de treino do run final
│       └── comparisons/      # figuras geradas para o relatório (PDF + PNG)
├── data/
│   ├── processed/            # CSVs usados pelas figuras (fold a fold, janela a janela)
│   └── summaries/            # run_summary / summary / ensemble_summary em JSON
├── metadata/
│   ├── experiments.json      # runs, comandos, configuração e métricas
│   └── artifacts.json        # catálogo de figuras, tabelas e arquivos de dados
├── scripts/
│   └── make_report_figures.py  # gera as Figuras 3 e 4 a partir dos CSVs reais
└── output/report.pdf         # artefato final
```

O diretório `build/` (auxiliares de compilação) é gerado e ignorado pelo git.

## Seções

| Arquivo | Conteúdo | Limite recomendado |
|---|---|---|
| `introduction.tex` | Contexto industrial, pergunta de engenharia, objetivo, quatro contribuições | 1 página |
| `methodology.tex` | Fonte e filtros dos dados (121.435 → 16.275 amostras), split, fluxo (Figura 1), baseline OLS, PINN, perda, configuração e métricas | 2 páginas |
| `results.tex` | Split fixo, parâmetros identificados, walk-forward, ensemble, ablação e diagnóstico do viés | 2 páginas |
| `conclusion.tex` | Resposta à pergunta, duas ressalvas, sete limitações, cinco trabalhos futuros | — |
| `appendix.tex` | Grids completos, resíduo por regime, membros do ensemble, reprodutibilidade/run registry e figuras complementares | — |

O texto de resultados ocupa mais que o limite recomendado (cerca de 3,5 páginas)
porque concentra cinco tabelas e três figuras; a alternativa seria mover a
ablação para o apêndice, enfraquecendo a seção onde a versão 0.7.0 é decidida.

## Como compilar

### Overleaf (pdfLaTeX — alvo do template)

1. Envie a pasta `report/` (ou o `.zip` dela) como projeto.
2. Compilador: **pdfLaTeX**; bibliografia: **BibTeX** (ou `latexmk`).
3. O preâmbulo usa `\ifPDFTeX`: em pdfLaTeX carrega `babel[brazilian]`, `T1` e
   `lmodern`; em XeLaTeX/LuaLaTeX carrega `fontspec` + `polyglossia`.

### Local

Com TeX Live completo (inclui `texlive-lang-portuguese`):

```bash
cd report
latexmk -pdf -bibtex main.tex
cp main.pdf output/report.pdf
```

Nesta máquina o TeX Live 2023 **não** tem o pacote de idioma português, então a
compilação validada usou XeLaTeX (mesmo layout, classe, margens e tipografia):

```bash
cd report
mkdir -p build
xelatex -interaction=nonstopmode -output-directory=build main.tex
(cd build && BIBINPUTS=..: bibtex main)
xelatex -interaction=nonstopmode -output-directory=build main.tex
xelatex -interaction=nonstopmode -output-directory=build main.tex
cp build/main.pdf output/report.pdf
```

Dependências (todas no TeX Live): `article`, `geometry`, `graphicx`, `booktabs`,
`amsmath`, `caption`, `subcaption`, `float`, `xcolor`, `microtype`, `tikz`,
`natbib`, `hyperref`; em pdfLaTeX também `babel-portuguese`, `inputenc` e
`lmodern`. O pacote `siunitx` **não** é usado.

## Como adicionar figuras

1. Copie o arquivo para `assets/figures/` no subdiretório adequado
   (`metrics/`, `experiments/`, `comparisons/`).
2. Use nome descritivo com versão: `erro_por_fold_v071.pdf`, nunca `fig2.png`.
3. Prefira PDF para gráficos vetoriais (usado nas figuras geradas); PNG para
   artefatos raster originais dos runs.
4. Inclua no texto com legenda e `\label`, e cite a figura no corpo:

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.9\linewidth]{assets/figures/comparisons/nome.pdf}
  \caption{Descrição do que a figura mostra e por que importa.}
  \label{fig:nome}
\end{figure}
```

5. Registre a origem em `metadata/artifacts.json` (run, arquivo original,
   métricas representadas e seção).

## Como adicionar tabelas

As tabelas ficam dentro da seção que as discute (evita duplicação de arquivos).
Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), `\small` ou
`\footnotesize`, e sempre legenda + `\label` + referência no texto. Ao criar uma
tabela nova, acrescente-a em `metadata/artifacts.json`.

## Habilitar/desabilitar o apêndice

Em `main.tex`, comente a linha:

```latex
\input{sections/appendix}
```

Isso remove o apêndice e as figuras/tabelas complementares; as referências
cruzadas a ele no corpo precisam ser removidas junto.

## Rastreabilidade

- `metadata/experiments.json`: 13 runs citados, com comando, configuração e
  métricas-chave; inclui o resumo do dataset e dos grids.
- `metadata/artifacts.json`: 7 figuras, 14 tabelas e 9 arquivos de dados, cada um
  com origem e seção.
- `data/processed/*.csv`: previsões por janela e métricas por fold, copiadas dos
  diretórios de artefatos dos runs.
- `data/summaries/*.json`: cópias dos resumos gerados pelos runs.

## Validação

- Compilação: XeLaTeX + BibTeX, 3 passagens, **14 páginas**, A4, 11 pt, margens de
  2,5 cm.
- Zero erros, zero `Overfull \hbox`, zero citações ou referências indefinidas.
- Todas as 7 figuras encontradas e incluídas; nenhuma página em branco.
- Aviso esperado no log local: `polyglossia: No hyphenation patterns were loaded
  for 'portuguese'`; no Overleaf com pdfLaTeX a hifenização é carregada por
  `babel-portuguese`, que é o alvo do template.

## Observações e pendências

1. **Template Overleaf:** não havia `main.tex`/`.cls`/`.zip` de template no
   repositório. O preâmbulo segue exatamente as características pedidas (article,
   A4, pt-BR, 2,5 cm, 11 pt, `graphicx`, `booktabs`, seções separadas com
   `\input`). Se o template oficial for fornecido, basta transplantar o preâmbulo
   e manter os `\input{sections/...}`.
2. **Rótulos em inglês:** as Figuras 2, 5, 6 e 7 são artefatos originais dos runs
   (copiadas sem edição, por rastreabilidade); seus eixos estão em inglês. As
   figuras geradas para o relatório estão em português.
3. **Painel de `Q_0`:** a figura original
   `physical_parameters_sensitivity.png` tem um painel que ordena `Q_0` antes de
   plotar (não é a série temporal); por isso ela **não** foi incluída. O catálogo
   a omite deliberadamente em vez de apresentá-la com interpretação errada.
4. **Referências de processo:** o envelope de 3,6--6,6 GJ/t e o consumo
   específico de 5--7,25 GJ/t vêm da literatura do projeto, cuja bibliografia não
   está versionada. O relatório cita apenas PINNs, TCN e as bibliotecas usadas;
   afirmações de processo ficam marcadas como externas no texto de origem
   (`docs/relatorio_tecnico.md` §12).
