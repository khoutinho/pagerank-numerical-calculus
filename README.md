# Análise Comparativa de Métodos Numéricos Aplicados ao Algoritmo PageRank

Implementação e comparação experimental do Método das Potências, Jacobi,
Gauss-Seidel e Eliminação de Gauss aplicados ao cálculo do PageRank.

## Instalação

Requer Python 3.12 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Verificações

Rode antes de abrir um PR:

```bash
ruff format --check .
ruff check .
pytest
```

## Formulação

O PageRank `r` satisfaz `r = αPr + (1 − α)v`, equivalente ao sistema linear
`Ar = b`, com `A = I − αP` e `b = (1 − α)v`.

- `P` é **coluna-estocástica**: `P[i, j] = 1/d_j` se existe link `j → i`.
  Atenção: `nx.google_matrix` usa a convenção transposta (linha-estocástica).
- Páginas sem links de saída recebem a coluna uniforme `1/n`.
- `v` é o vetor uniforme `1/n`.
- Autolaços são descartados por padrão
  (`build_transition_matrix(G, keep_self_loops=False)`).

## Dados

- **Grafos sintéticos**: `src.graphs.random_graph(n, avg_out_degree, seed)`,
  Erdős–Rényi dirigido.
- **Exemplo manual**: `src.graphs.example_graph()`, 5 páginas.
- **Rede real**: [Email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html),
  do Stanford Network Analysis Project (SNAP), versionada em
  `data/real/email-Eu-core.txt.gz` e carregada por
  `src.graphs.load_email_eu_core()`. 1.005 nós, 25.571 arestas (642 autolaços).
  Referências do dataset:
  - Hao Yin, Austin R. Benson, Jure Leskovec e David F. Gleich.
    *Local Higher-order Graph Clustering*. KDD, 2017.
  - Jure Leskovec, Jon Kleinberg e Christos Faloutsos.
    *Graph Evolution: Densification and Shrinking Diameters*. ACM TKDD, 2007.

## Contrato dos métodos

Todo método em `src/methods/` expõe
`solve(P, alpha=0.85, tolerance=1e-8, max_iterations=10_000) -> SolverResult`
e é registrado em `src.methods.SOLVERS`. As regras completas (critério de
parada, histórico de resíduos, não convergência, métodos diretos) estão em
`src/methods/base.py`.

O critério de parada de todos os métodos é `src.pagerank.residual`, que
calcula `‖Ar − b‖₁`. Não reimplemente o resíduo em outro lugar.

O tempo de execução não faz parte do resultado: ele é medido pela
infraestrutura de benchmark (`src.benchmark`).

## Estrutura

```text
data/real/               # Email-Eu-core (SNAP)
experiments/
├── validation.py          # E01 — Pessoa 3
├── method_equivalence.py  # E02 — Pessoa 2
├── convergence.py         # E03 — Pessoa 4
├── scalability.py         # E04 — Pessoa 4
├── tolerance.py           # E05 — Pessoa 3
└── real_network.py        # E06 — Pessoa 1
results/
├── figures/             # PNGs gerados pelos experimentos
└── tables/              # CSVs gerados pelos experimentos
src/
├── graphs.py            # exemplo, grafos sintéticos e rede real
├── pagerank.py          # G → P, P → (A, b) e resíduo
├── benchmark.py         # medição de tempo dos métodos — Pessoa 4
├── visualization.py     # gráficos e tabelas — Pessoa 4
└── methods/
    ├── base.py          # SolverResult e Solver (contrato)
    ├── power.py         # Pessoa 1
    ├── jacobi.py        # Pessoa 2
    ├── gauss_seidel.py  # Pessoa 2
    └── gaussian_elimination.py  # Pessoa 3
tests/
├── test_contract.py     # regras que todo método registrado deve cumprir
├── test_graphs.py       # grafos e matriz de transição
├── test_power.py        # Método das Potências
├── test_jacobi.py       # Método de Jacobi
├── test_gauss_seidel.py # Método de Gauss-Seidel
├── test_method_equivalence.py
├── test_gaussian_elimination.py  # Eliminação de Gauss
├── test_validation.py   # funções do E01
├── test_tolerance.py    # funções do E05
├── test_pagerank.py     # sistema linear e resíduo
├── test_benchmark.py    # infraestrutura de benchmark
├── test_visualization.py # gráficos e tabelas
├── test_convergence.py  # funções do E03
├── test_scalability.py  # funções do E04
└── test_real_network.py # funções do E06
```

Os quatro métodos estão implementados.

## Experimentos

Cada experimento roda a partir da raiz do repositório e grava os seus
resultados em `results/`.

| ID | Experimento | Comando | Saídas |
|---|---|---|---|
| E01 | Validação numérica (NumPy e NetworkX) | `python -m experiments.validation` | `results/tables/e01_validation.csv` |
| E02 | Equivalência Jacobi × Potências | `python -m experiments.method_equivalence` | `results/tables/e02_equivalence.csv`, `results/figures/e02_equivalence.png` |
| E03 | Convergência e fator de amortecimento | `python -m experiments.convergence` | `results/tables/e03_convergence.csv`, `results/figures/e03_convergence.png` |
| E04 | Escalabilidade e desempenho (leva ~2 min) | `python -m experiments.scalability` | `results/tables/e04_*.csv`, `results/figures/e04_scalability.png` |
| E05 | Influência da tolerância na precisão | `python -m experiments.tolerance` | `results/tables/e05_tolerance.csv`, `results/figures/e05_tolerance.png` |
| E06 | Aplicação em rede real (Email-Eu-core) | `python -m experiments.real_network` | `results/tables/e06_*.csv`, `results/figures/e06_top20_subgraph.png` |
