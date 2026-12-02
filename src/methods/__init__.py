"""Registro dos métodos numéricos.

A infraestrutura de benchmark percorre ``SOLVERS`` sem precisar importar
cada método individualmente.
"""

from src.methods import gauss_seidel, gaussian_elimination, jacobi, power
from src.methods.base import Solver, SolverResult

SOLVERS: dict[str, Solver] = {
    "power": power.solve,
    "jacobi": jacobi.solve,
    "gauss_seidel": gauss_seidel.solve,
    "gaussian_elimination": gaussian_elimination.solve,
}

__all__ = ["SOLVERS", "Solver", "SolverResult"]
