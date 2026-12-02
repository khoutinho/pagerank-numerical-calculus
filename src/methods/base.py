"""Contrato comum a todos os métodos numéricos.

Todo método expõe uma função ``solve`` com a assinatura de :class:`Solver`
e devolve um :class:`SolverResult`. O tempo de execução não faz parte do
resultado: ele é medido externamente pela infraestrutura de benchmark.

Convenções:

- O critério de parada é ``src.pagerank.residual(P, r, alpha) < tolerance``.
- ``residual_history[0]`` é o resíduo do vetor inicial (uniforme) e
  ``residual_history[k]`` o resíduo após ``k`` atualizações.
- ``iterations`` é o número de atualizações realizadas; o vetor devolvido é
  aquele cujo resíduo foi medido por último.
- Ao atingir ``max_iterations`` sem convergir, o método devolve o último
  vetor com ``converged=False``, sem lançar exceção.
- Métodos diretos usam ``iterations=None``, ``residual_history=[]`` e
  ``converged=None``, ignorando ``tolerance`` e ``max_iterations``.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class SolverResult:
    solution: np.ndarray
    iterations: int | None
    residual: float
    residual_history: list[float] = field(default_factory=list)
    converged: bool | None = None


class Solver(Protocol):
    def __call__(
        self,
        P: np.ndarray,
        alpha: float = 0.85,
        tolerance: float = 1e-8,
        max_iterations: int = 10_000,
    ) -> SolverResult: ...
