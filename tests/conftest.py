import numpy as np
import pytest


@pytest.fixture
def small_P() -> np.ndarray:
    """Matriz coluna-estocástica de 4 páginas, com a página 3 sem links de saída.

    Links: 0→1, 0→2, 1→2, 2→0, 2→1. Montada à mão até ``graphs.py`` existir.
    """
    return np.array(
        [
            [0.0, 0.0, 0.5, 0.25],
            [0.5, 0.0, 0.5, 0.25],
            [0.5, 1.0, 0.0, 0.25],
            [0.0, 0.0, 0.0, 0.25],
        ]
    )
