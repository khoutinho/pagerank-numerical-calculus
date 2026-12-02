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

As mesmas que o CI executa em cada PR:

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

## Contrato dos métodos

Todo método em `src/methods/` expõe
`solve(P, alpha=0.85, tolerance=1e-8, max_iterations=10_000) -> SolverResult`
e é registrado em `src.methods.SOLVERS`. As regras completas (critério de
parada, histórico de resíduos, não convergência, métodos diretos) estão em
`src/methods/base.py`.

O critério de parada de todos os métodos é `src.pagerank.residual`, que
calcula `‖Ar − b‖₁`. Não reimplemente o resíduo em outro lugar.

O tempo de execução não faz parte do resultado: ele é medido pela
infraestrutura de benchmark.

## Estrutura

```text
src/
├── pagerank.py          # P → (A, b) e resíduo
└── methods/
    ├── base.py          # SolverResult e Solver (contrato)
    ├── power.py         # Pessoa 1
    ├── jacobi.py        # Pessoa 2
    ├── gauss_seidel.py  # Pessoa 2
    └── gaussian_elimination.py  # Pessoa 3
tests/
└── test_contract.py     # regras que todo método registrado deve cumprir
```

Os métodos ainda são implementações provisórias (stubs) que resolvem o sistema
com `np.linalg.solve`, para que o benchmark e os experimentos possam ser
desenvolvidos em paralelo. Cada responsável substitui o seu stub pela
implementação real.

## Convenções

- Nomes no código em inglês; docstrings, comentários e commits em português.
- `main` protegida: toda mudança entra por PR com ao menos 1 aprovação e CI verde.
